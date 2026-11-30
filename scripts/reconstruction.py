import gc
import os
from pathlib import Path

CURR_DIR = Path(__file__).resolve().parent
TENSORBOARD_LOG_DIR = Path(CURR_DIR.parent, ".logs")
JAX_CACHE_DIR = Path(CURR_DIR.parent, ".jax_cache")

os.environ["XLA_CLIENT_MEM_FRACTION"] = "0.9"
os.environ["XLA_FLAGS"] = (
    '--xla_gpu_triton_gemm_any=true '
    '--xla_gpu_enable_latency_hiding_scheduler=true '
    '--xla_gpu_enable_command_buffer="" '
)
os.environ["JAX_ENABLE_COMPILATION_CACHE"] = 'yes'
os.environ["JAX_COMPILATION_CACHE_DIR"] = JAX_CACHE_DIR.as_posix()
os.environ["TF_CPP_MIN_LOG_LEVEL"]='0'

import numpy as np

import jax
import jax.numpy as jnp
import flax.nnx as nnx
from flax.metrics import tensorboard
import optax

import tensorflow_datasets as tfds

from mamba3.mamba3 import Mamba3_Config

from cnn import CNNEncoder, CNNDecoder
from mamba import Mamba3Encoder

from util import sigreg, ThickMaterialBar

from rich.console import Console
from rich.progress import (
    TextColumn,
    Progress,
    TimeRemainingColumn,
    BarColumn
)

console = Console(width=100, force_terminal=True)
epoch_progress = Progress(
    TextColumn("[bold]{progress.description[task.description]}"),
    BarColumn(),
    "•",
    "[progress.percentage]{task.percentage:>3.1f}%",
    TimeRemainingColumn(True),
    console=console
)

@jax.jit
def reconstruct_image(encoder: nnx.Module, decoder: nnx.Module, image: jax.Array):
    return decoder(encoder(image))

@jax.jit
def loss_fn(
    model: Mamba3Encoder, 
    image: jax.Array, 
    rngs: nnx.Rngs
):
    bottleneck = model.encoder(image)
    reconstructed_image = model.decoder(bottleneck)
    reconstruction_loss = jnp.mean((image - reconstructed_image)**2, axis=(1,2)).mean()
    sigreg_loss = sigreg(bottleneck, rngs=rngs).mean()
    vic_loss_mean = jnp.mean((jnp.mean(image, axis=(1,2)) - jnp.mean(reconstructed_image, axis=(1,2)))**2)
    vic_loss_var = jnp.mean((jnp.var(image, axis=(1,2)) - jnp.var(reconstructed_image, axis=(1,2)))**2)
    loss = reconstruction_loss + sigreg_loss + vic_loss_mean + vic_loss_var
    return loss

@jax.jit
def reconstruction_loss(encoder, decoder, image):
    reconstructed_image = decoder(encoder(image))
    return jnp.mean((image - reconstructed_image)**2, axis=(1,2)).mean()

class EncoderDecoder(nnx.Module):
    def __init__(self, encoder: nnx.Module, decoder: nnx.Module):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def __call__(self, image: jax.Array):
        bottleneck = self.encoder(image)
        reconstruction = self.decoder(bottleneck)
        return bottleneck, reconstruction

def loop(
    model: EncoderDecoder, 
    optimizer: nnx.Optimizer,
    train_images: jax.Array, 
    test_images: jax.Array,
    writer: tensorboard.SummaryWriter, 
    iterations: int,
    epoch: int,
    *, 
    rngs: nnx.Rngs
):
    # Shuffle data and rebatch at the start of each epoch
    train_perm_key = rngs()
    test_perm_key = rngs()
    batch_train_images = jax.random.permutation(train_perm_key, jnp.array(train_images))
    batch_test_images = jax.random.permutation(test_perm_key, jnp.array(test_images))

    # Split data into batches
    batch_train_images = jnp.split(jnp.astype(train_images, jnp.bfloat16) / 256, NUM_TRAIN_BATCHES)
    batch_test_images = jnp.split(jnp.astype(test_images, jnp.bfloat16) / 256, NUM_TEST_BATCHES)

    batch_losses = []
    iteration = epoch * NUM_TRAIN_BATCHES + 1
    for train_batch in batch_train_images:
        loss, grads = nnx.value_and_grad(loss_fn)(
            model, train_batch, rngs
        )

        batch_losses.append(loss)
        writer.scalar("train loss", float(loss), iterations)
        optimizer.update(model, grads)
        iterations += 1

    epoch_loss = sum(batch_losses) / len(batch_losses)

    batch_test_losses = []
    iteration = epoch * NUM_TEST_BATCHES + 1
    for test_batch in batch_test_images:
        test_loss = reconstruction_loss(model.encoder, model.decoder, test_batch)
        writer.scalar("test loss", float(test_loss), iteration)
        batch_test_losses.append(test_loss)
        iteration += 1

    test_loss = sum(batch_test_losses) / len(batch_test_losses)

    # Display a random image from each batch
    choice_key = rngs()
    sample_images = jax.random.choice(choice_key, jnp.array(test_images) / 256, shape=(5,))
    sample_reconstructed = reconstruct_image(model.encoder, model.decoder, sample_images) * 256
    writer.image("Image samples", np.array(sample_images), max_outputs=5, step=epoch+1)
    writer.image("Reconstructed Images", np.array(sample_reconstructed), max_outputs=5, step=epoch+1)
    
    return model, optimizer, epoch_loss, test_loss

if __name__ == "__main__":
    cfg = Mamba3_Config(
        hidden_dims=32,
        state_dims=8, 
        heads=4,
        rank_size=4,
        mlp_inner_dims=64,
        num_mamba_layers=2
    )

    train_images = tfds.as_numpy(
        tfds.load("mnist", split="train", batch_size=-1, as_supervised=True)
    )[0]
    test_images = tfds.as_numpy(
        tfds.load("mnist", split="test", batch_size=-1, as_supervised=True)
    )[0]

    NUM_EPOCHS = 10
    TRAIN_BATCH_SIZE = 32
    TEST_BATCH_SIZE = 16
    NUM_TRAIN_BATCHES = train_images.shape[0] // TRAIN_BATCH_SIZE
    NUM_TEST_BATCHES = test_images.shape[0] // TEST_BATCH_SIZE

    console.print("Dataset shape:")
    console.print(f"train images shape: {train_images[0].shape}")
    console.print(f"test images shape: {test_images[0].shape}")

    console.print("-"*100, style="bold")
    console.print("Mamba Reconstruction", style="bold", justify="center")
    console.print("-"*100, style="bold")

    tx = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adam(
            learning_rate=optax.warmup_cosine_decay_schedule(
                4e-5, 3e-3, 
                warmup_steps=8_000, 
                decay_steps=24_000, 
                end_value=1e-5) 
        )
    )

    rngs = nnx.Rngs(29, param=41)
    encoder = Mamba3Encoder(cfg, bottleneck_len=4, bottleneck_dims=32, rngs=rngs)
    decoder = CNNDecoder(bottleneck_len=4, bottleneck_dims=32, phases=[16, 8, 4, 2], rngs=rngs)
    model = EncoderDecoder(encoder, decoder)
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)

    writer = tensorboard.SummaryWriter(
        Path(TENSORBOARD_LOG_DIR, "mamba_reconstruction").as_posix()
    )
    taskid = epoch_progress.add_task("Epochs", total=NUM_EPOCHS)
    epoch_progress.update(task_id=taskid, completed=0, description=f"Epoch 1/{NUM_EPOCHS}")
    for epoch in range(NUM_EPOCHS):
        epoch_progress.update(taskid, total=NUM_EPOCHS, advance=1, description=f"Epoch {min(epoch+2, NUM_EPOCHS)}/{NUM_EPOCHS}", refresh=True)

        model, optimizer, train_loss, test_loss = loop(
            model, optimizer, train_images, test_images, writer, iterations=epoch * NUM_TRAIN_BATCHES + 1, epoch=epoch, rngs=rngs
        )

        epoch_progress.print(
            f"Epoch {epoch+1}/{NUM_EPOCHS} | Train loss: {train_loss} | Test loss: {test_loss}"
        )
        epoch_progress.print("-"*100)

    writer.flush()
    writer.close()

    console.print("-"*100, style="bold")
    console.print("CNN Reconstruction", style="bold", justify="center")
    console.print("-"*100, style="bold")

    rngs = nnx.Rngs(29, param=41)
    encoder = CNNEncoder(bottleneck_len=1, bottleneck_dims=32, phases=[2, 4, 8, 16], rngs=rngs)
    decoder = CNNDecoder(bottleneck_len=1, bottleneck_dims=32, phases=[16, 8, 4, 2], rngs=rngs)
    model = EncoderDecoder(encoder, decoder)
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)

    writer = tensorboard.SummaryWriter(
        Path(TENSORBOARD_LOG_DIR, "cnn_reconstruction").as_posix()
    )
    taskid = epoch_progress.add_task("Epochs", total=NUM_EPOCHS)
    epoch_progress.update(task_id=taskid, completed=0, description=f"Epoch 1/{NUM_EPOCHS}")
    for epoch in range(NUM_EPOCHS):
        epoch_progress.update(taskid, total=NUM_EPOCHS, advance=1, description=f"Epoch {min(epoch+2, NUM_EPOCHS)}/{NUM_EPOCHS}", refresh=True)

        model, optimizer, train_loss, test_loss = loop(
            model, optimizer, train_images, test_images, writer, iterations=epoch * NUM_TRAIN_BATCHES + 1, epoch=epoch, rngs=rngs
        )

        epoch_progress.print(
            f"Epoch {epoch+1}/{NUM_EPOCHS} | Train loss: {train_loss} | Test loss: {test_loss}"
        )
        epoch_progress.print("-"*100)
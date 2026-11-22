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

from mamba3.mamba3 import Mamba3_Config, Mamba3
from mamba3.nn.linear import MLP
from mamba3.nn.norm import RMSNorm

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

class Mamba3Encoder(nnx.Module):
    def __init__(self, cfg: Mamba3_Config, bottleneck_dims: int, *, rngs: nnx.Rngs):
        super().__init__()

        self.n_layers = 2 * cfg.num_mamba_layers

        self.x_padding = nnx.Param(
            nnx.initializers.normal()(rngs(), (cfg.hidden_dims,))
        )

        self.in_proj = nnx.Conv(1, cfg.hidden_dims, (4,4), strides=(4,4), rngs=rngs)
        self.in_norm = RMSNorm(cfg.hidden_dims, rngs=rngs)

        norms = []
        layers = []
        for i in range(self.n_layers):
            if i % 2 == 0:
                layers.append(Mamba3(cfg, rngs=rngs))
            else:
                layers.append(MLP(cfg.hidden_dims, cfg.mlp_inner_dims, cfg.mlp_act_fn, rngs=rngs))
            norms.append(RMSNorm(cfg.hidden_dims, rngs=rngs))

        self.layers = nnx.List(layers)
        self.norms = nnx.List(norms)

        self.out_proj = nnx.Linear(cfg.hidden_dims, bottleneck_dims, rngs=rngs)
        self.out_mlp = MLP(bottleneck_dims, cfg.mlp_inner_dims, rngs=rngs)

    def __call__(self, x: jax.Array):
        x = self.in_proj(x)
        x = x.reshape(x.shape[0], x.shape[1] * x.shape[2], x.shape[3])
        padding = self.x_padding.get_value()[None,None,:].repeat(x.shape[0], axis=0)
        x = jnp.concatenate([x, padding], axis=1)
        output = jnp.zeros_like(x) + x
        for i, layer in enumerate(self.layers):
            if i % 2 == 0:
                output = output + layer(self.norms[i](x))[1]
            else:
                output = output + layer(self.norms[i](x))

        bottleneck = self.out_proj(output[:,-1,:])
        bottleneck = self.out_mlp(bottleneck)

        return output, bottleneck

class Decoder(nnx.Module):
    def __init__(self, cfg: Mamba3_Config, bottleneck_dims: int, *, rngs: nnx.Rngs):
        super().__init__()
        self.in_proj = nnx.Linear(bottleneck_dims, cfg.hidden_dims, rngs=rngs)

        num_layers = cfg.num_mamba_layers * 2 + 1

        layers = []
        norms = []
        for i in range(num_layers):
            if i % 2 == 0:
                layers.append(Mamba3(cfg, rngs=rngs))
            else:
                layers.append(MLP(cfg.hidden_dims, cfg.mlp_inner_dims, rngs=rngs))
            norms.append(RMSNorm(cfg.hidden_dims, rngs=rngs))
        self.layers = nnx.List(layers)
        self.norms = nnx.List(norms)
        
        self.padding = nnx.Param(
            nnx.initializers.normal()(rngs(), (cfg.hidden_dims,))
        )

        self.out_proj = nnx.Linear(
            cfg.hidden_dims,
            16,
            rngs=rngs
        )

    def __call__(self, x: jax.Array):
        x = self.in_proj(x[:,None,:])
        image_padding = self.padding.get_value()[None,:].repeat(49, axis=0)
        x = jnp.concat(
            [x, image_padding[None,:].repeat(x.shape[0], axis=0)], axis=1
        )
        print(x.shape)
        output = jnp.zeros_like(x) + x
        for i, layer in enumerate(self.layers):
            if i % 2 == 0:
                output = output + layer(self.norms[i](output))[1]
            else:
                output = output + layer(self.norms[i](output))

        image = self.out_proj(output)[:,1:]
        image = jnp.split(image, 4, axis=-1)
        image = jnp.stack(image, axis=2)
        image = image.reshape(x.shape[0], 28, 28, 1)
        image = jax.nn.sigmoid(image)
        
        return image

class EncoderDecoder(nnx.Module):
    def __init__(self, cfg: Mamba3_Config, bottleneck_dims: int, rngs: nnx.Rngs):
        super().__init__()
        self.bottleneck_dims = bottleneck_dims
        self.encoder = Mamba3Encoder(cfg, bottleneck_dims, rngs=rngs)
        self.decoder = Decoder(cfg, bottleneck_dims, rngs=rngs)

    def __call__(self, image: jax.Array):
        output, bottleneck = self.encoder(image)
        reconstructed_image = self.decoder(jax.lax.stop_gradient(bottleneck)) 
        return output, bottleneck, reconstructed_image

@jax.jit
def reconstruct_image(encoder: Mamba3Encoder, decoder: Decoder, image: jax.Array):
    return decoder(encoder(image)[1])

@jax.jit
def loss_fn(
    model: Mamba3Encoder, 
    image: jax.Array, 
    srho: float,
    rngs: nnx.Rngs
):
    output, _, reconstructed_image = model(image)
    reconstruction_loss = jnp.mean((image - reconstructed_image)**2)
    sigreg_loss = sigreg(output, rngs=rngs).mean()
    vic_loss_mean = (jnp.mean(image) - jnp.mean(reconstructed_image))**2
    vic_loss_var = jnp.mean((jnp.var(image) - jnp.var(reconstructed_image))**2)
    loss = reconstruction_loss + srho * sigreg_loss + vic_loss_mean + vic_loss_var
    return loss

@jax.jit
def reconstruction_loss(encoder, decoder, image):
    reconstructed_image = decoder(encoder(image)[-1])
    return jnp.mean((image - reconstructed_image)**2)

if __name__ == "__main__":
    cfg = Mamba3_Config(
        hidden_dims=32,
        state_dims=8, 
        heads=4,
        rank_size=4,
        mlp_inner_dims=56,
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
    console.print("Reconstruction", style="bold", justify="center")
    console.print("-"*100, style="bold")

    rngs = nnx.Rngs(29, param=41)
    model = EncoderDecoder(cfg, bottleneck_dims=54, rngs=rngs)

    tx = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adam(
            learning_rate=optax.warmup_cosine_decay_schedule(
                4e-5, 3e-3, 
                warmup_steps=8_000, 
                decay_steps=24_000, 
                end_value=1e-5), 
            b2=0.995
        )
    )
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)

    writer = tensorboard.SummaryWriter(
        Path(TENSORBOARD_LOG_DIR, "reconstruction").as_posix()
    )
    taskid = epoch_progress.add_task("Epochs", total=NUM_EPOCHS)
    epoch_progress.update(task_id=taskid, completed=0, description=f"Epoch 1/{NUM_EPOCHS}")
    for epoch in range(NUM_EPOCHS):
        epoch_progress.update(taskid, total=NUM_EPOCHS, advance=1, description=f"Epoch {min(epoch+2, NUM_EPOCHS)}/{NUM_EPOCHS}", refresh=True)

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
                model, train_batch, 0.05, rngs
            )

            batch_losses.append(loss)
            writer.scalar("train loss", float(loss), iteration)
            optimizer.update(model, grads)
            iteration += 1

        epoch_loss = sum(batch_losses) / len(batch_losses)

        batch_test_losses = []
        iteration = epoch * NUM_TEST_BATCHES + 1
        for test_batch in batch_test_images:
            test_loss = reconstruction_loss(model.encoder, model.decoder, test_batch)
            writer.scalar("test loss", float(test_loss), iteration)
            batch_test_losses.append(test_loss)
            iteration += 1

        # Display a random image from each batch
        choice_key = rngs()
        sample_images = jax.random.choice(choice_key, jnp.array(test_images) / 256, shape=(5,))
        sample_reconstructed = reconstruct_image(model.encoder, model.decoder, sample_images) * 256
        writer.image("Image samples", np.array(sample_images), max_outputs=5, step=epoch)
        writer.image("Reconstructed Images", np.array(sample_reconstructed), max_outputs=5, step=epoch)

        epoch_test_loss = sum(batch_test_losses) / len(batch_test_losses)

        epoch_progress.print(
            f"Epoch {epoch+1}/{NUM_EPOCHS} loss: {epoch_loss}\n"
            f"Test loss: {epoch_test_loss}"
        )
        epoch_progress.print("-"*100)


    writer.flush()
    writer.close()
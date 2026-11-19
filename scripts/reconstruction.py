import gc
import os
os.environ["XLA_CLIENT_MEM_FRACTION"] = "0.85"

from pathlib import Path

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

CURR_DIR = Path(__file__).resolve().parent
TENSORBOARD_LOG_DIR = Path(CURR_DIR.parent, ".logs")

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
    def __init__(self, cfg: Mamba3_Config, *, rngs: nnx.Rngs):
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

        self.out_proj = MLP(cfg.hidden_dims, cfg.mlp_inner_dims, rngs=rngs)

    def __call__(self, x: jax.Array):
        x = self.in_proj(x)
        x = x.reshape(x.shape[0], x.shape[1] * x.shape[2], x.shape[3])
        padding = self.x_padding.get_value()[None,None,:].repeat(x.shape[0], axis=0)
        x = jnp.concatenate([x, padding], axis=1)
        output = jnp.zeros_like(x) + self.in_norm(x)
        for i, layer in enumerate(self.layers):
            if i % 2 == 0:
                output = output + layer(self.norms[i](x))[1]
            else:
                output = output + layer(self.norms[i](x))

        bottleneck = self.out_proj(output[:,-1])

        return output, bottleneck

class Decoder(nnx.Module):
    def __init__(self, cfg: Mamba3_Config, *, rngs: nnx.Rngs):
        super().__init__()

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
            1,
            rngs=rngs
        )

    def __call__(self, x: jax.Array):
        image_padding = self.padding.get_value()[None,:].repeat(784, axis=0)
        x = jnp.concat(
            [x[:,None,:], image_padding[None,:].repeat(x.shape[0], axis=0)], axis=1
        )
        output = jnp.zeros_like(x) + x
        for i, layer in enumerate(self.layers):
            if i % 2 == 0:
                output = output + layer(self.norms[i](output))[1]
            else:
                output = output + layer(self.norms[i](output))

        image = self.out_proj(output)[:,1:]
        image = jnp.split(image, 28, axis=1)
        image = jnp.stack(image, axis=1)
        image = jax.nn.sigmoid(image)
        
        return image

@jax.jit
def encoder_loss_fn(
    model: Mamba3Encoder, 
    decoder: Decoder, 
    image: jax.Array, 
    lam: float,
    rngs: nnx.Rngs
):
    output, bottleneck = model(image)
    generated_image = decoder(bottleneck)
    reconstruction_loss = jnp.mean((image - generated_image)**2)
    sigreg_loss = sigreg(output, rngs=rngs).mean()
    loss = lam * reconstruction_loss + (1 - lam) * sigreg_loss
    return loss, bottleneck

@jax.jit
def decoder_loss_fn(model: Decoder, bottleneck: jax.Array, image: jax.Array):
    generated_image = model(bottleneck)
    return jnp.mean((image - generated_image)**2)

if __name__ == "__main__":
    cfg = Mamba3_Config(
        hidden_dims=32,
        state_dims=8, 
        heads=4,
        rank_size=4,
        mlp_inner_dims=52,
        num_mamba_layers=6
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
    encoder = Mamba3Encoder(cfg, rngs=rngs)
    decoder = Decoder(cfg, rngs=rngs)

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
    encoder_optimizer = nnx.Optimizer(encoder, tx, wrt=nnx.Param)
    decoder_optimizer = nnx.Optimizer(decoder, tx, wrt=nnx.Param)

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

        batch_encoder_losses = []
        batch_decoder_losses = []
        iteration = epoch * NUM_TRAIN_BATCHES + 1
        for train_batch in batch_train_images:
            (encoder_loss, bottleneck), encoder_grads = nnx.value_and_grad(encoder_loss_fn)(
                encoder, decoder, train_batch, 0.95, rngs
            )
            decoder_loss, decoder_grads = nnx.value_and_grad(decoder_loss_fn)(
                decoder, bottleneck, train_batch, rngs
            )

            batch_encoder_losses.append(encoder_loss)
            batch_decoder_losses.append(decoder_loss)
            writer.scalar("encoder train loss", float(encoder_loss), iteration)
            writer.scalar("decoder train loss", float(decoder_loss), iteration)
            encoder_optimizer.update(encoder, encoder_grads)
            decoder_optimizer.update(decoder, decoder_grads)
            iteration += 1

        epoch_encoder_loss = sum(batch_encoder_losses) / len(batch_encoder_losses)
        epoch_decoder_loss = sum(batch_decoder_losses) / len(batch_decoder_losses)

        batch_test_losses = []
        iteration = epoch * NUM_TEST_BATCHES + 1
        for test_batch in batch_train_images:
            _, bottleneck = encoder(test_batch)
            reconstructed_images = decoder(bottleneck)
            test_loss = jnp.mean((reconstructed_images - test_batch)**2)
            batch_test_losses.append(test_loss)
            writer.scalar("test loss", float(test_loss), iteration)

            iteration += 1

        # Display a random image from each batch
        choice_key = rngs()
        sample_images = jax.random.choice(choice_key, jnp.array(test_images), shape=(5,)),
        sample_reconstructed = decoder(encoder(sample_images / 256)[-1]) * 256
        writer.image("Image samples", np.array(sample_images), max_outputs=5, step=epoch)
        writer.image("Reconstructed Images", np.array(sample_reconstructed), max_outputs=5, step=epoch)

        epoch_test_loss = sum(batch_test_losses) / len(batch_test_losses)

        epoch_progress.print(
            f"Epoch {epoch+1}/{NUM_EPOCHS} encoder loss: {epoch_encoder_loss} | decoder loss: {epoch_decoder_loss}\n"
            f"Test loss: {batch_test_losses}"
        )
        epoch_progress.print("-"*100)

        del train_images, test_images
        gc.collect()

    writer.flush()
    writer.close()
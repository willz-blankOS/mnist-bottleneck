"""
    Compatibility test between mamba3 and sigreg, here we force
    representations from every image to be an isotropic gaussian 
    distribution. The result is a mamba3 encoder that acts as a
    classifier for 
"""
import gc
import os
os.environ["XLA_CLIENT_MEM_FRACTION"] = "0.85"

from pathlib import Path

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

class Mamba3Model(nnx.Module):
    def __init__(self, cfg: Mamba3_Config, *, rngs: nnx.Rngs):
        super().__init__()

        self.n_layers = cfg.num_mamba_layers# * 2

        self.x_padding = nnx.Param(
            nnx.initializers.normal()(rngs(), (cfg.hidden_dims,))
        )

        self.in_proj = nnx.Conv(1, cfg.hidden_dims, (4,4), strides=(4,4), rngs=rngs)
        self.in_norm = RMSNorm(cfg.hidden_dims, rngs=rngs)

        norms = []
        layers = []
        for i in range(self.n_layers):
            #if i % 2 == 0:
            layers.append(Mamba3(cfg, rngs=rngs))
            #else:
            #    layers.append(MLP(cfg.hidden_dims, cfg.mlp_inner_dims, cfg.mlp_act_fn, rngs=rngs))
            norms.append(RMSNorm(cfg.hidden_dims, rngs=rngs))

        self.layers = nnx.List(layers)
        self.norms = nnx.List(norms)

        self.out_proj = nnx.Linear(cfg.hidden_dims, 10, rngs=rngs)
        self.out_norm = RMSNorm(cfg.hidden_dims, rngs=rngs)

    def __call__(self, x: jax.Array):
        x = self.in_proj(x)
        x = x.reshape(x.shape[0], x.shape[1] * x.shape[2], x.shape[3])
        padding = self.x_padding.get_value()[None,None,:]
        x = jnp.concatenate([x, padding.repeat(x.shape[0], axis=0)], axis=1)
        output = jnp.zeros_like(x) + x
        for i, layer in enumerate(self.layers):
            #if i % 2 == 0:
            output = output + layer(self.norms[i](output))[-1]
            #else:
            #    output = output + layer(self.norms[i](output))

        logits = self.out_proj(self.out_norm(output)[:,-1])

        return output, logits

@jax.jit
def simple_loss_fn(model: Mamba3Model, x: jax.Array, label: jax.Array):
    _, logits = model(x)
    return optax.softmax_cross_entropy(logits, label).mean()

@jax.jit
def loss_fn_w_sigreg(model: Mamba3Model, x: jax.Array, label: jax.Array, lam: float, rngs: nnx.Rngs):
    z, logits = model(x)
    loss = lam * optax.softmax_cross_entropy(logits, label).mean() + (1 - lam) * sigreg(z, rngs=rngs).mean()
    return loss

def training_loop(
        images: jax.Array, 
        labels: jax.Array, 
        model: Mamba3Model, 
        optimizer: nnx.Optimizer,
        writer: tensorboard.SummaryWriter,
        iteration: int = 1,
        use_sigreg: bool = False,
        *,
        rngs: nnx.Rngs
    ):
    batch_losses = []
    for i, batch in enumerate(zip(images, labels)):
        image, label = batch

        if use_sigreg:
            loss, grads = nnx.value_and_grad(loss_fn_w_sigreg)(
                model, image, label, 0.95, rngs
            )
        else:
            loss, grads = nnx.value_and_grad(simple_loss_fn)(
                model, image, label
            )

        batch_losses.append(loss)
        writer.scalar("training loss", float(loss), step=iteration)
        iteration += 1
        optimizer.update(model, grads)

    epoch_loss = sum(batch_losses) / len(batch_losses)

    return model, optimizer, epoch_loss

def test_loop(images: jax.Array, labels: jax.Array, model: Mamba3Model, writer: tensorboard.SummaryWriter, iteration: int = 1):
    batch_losses = []
    for i, batch in enumerate(zip(images, labels)):
        image, label = batch

        loss = simple_loss_fn(model, image, label)

        batch_losses.append(loss)
        writer.scalar("test loss", float(loss), step=iteration)
        iteration += 1

    epoch_loss = sum(batch_losses) / len(batch_losses)

    return epoch_loss

if __name__ == "__main__":
    cfg = Mamba3_Config(
        hidden_dims=16,
        state_dims=4, 
        heads=4,
        rank_size=4,
        mlp_inner_dims=28,
        num_mamba_layers=6
    )

    train_data = tfds.as_numpy(tfds.load("mnist", split="train", batch_size=-1, as_supervised=True))
    test_data = tfds.as_numpy(tfds.load("mnist", split="test", batch_size=-1, as_supervised=True))

    NUM_TRAIN_BATCHES = train_data[0].shape[0] // 16
    NUM_TEST_BATCHES = test_data[0].shape[0] // 16

    NUM_EPOCHS = 10

    console.print("Data Shapes:")
    console.print(f"train image shape: {train_data[0].shape}")
    console.print(f"train labels shape: {train_data[1].shape}")
    console.print(f"test image shape: {test_data[0].shape}")
    console.print(f"test labels shape: {test_data[1].shape}")

    console.print("-"*75, style="bold")
    console.print("Basic Classification", style="bold")
    console.print("-"*75, style="bold")
    
    rngs = nnx.Rngs(21, param=45)
    model = Mamba3Model(cfg, rngs=rngs)
    tx = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adam(
            learning_rate=optax.warmup_cosine_decay_schedule(
                4e-5, 3e-3, 
                warmup_steps=8_000, 
                decay_steps=24_000, 
                end_value=1e-5), 
            b2=0.998
        )
    )
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)

    writer = tensorboard.SummaryWriter(
        Path(TENSORBOARD_LOG_DIR, "basic_classification").as_posix()
    )
    taskid = epoch_progress.add_task("Epochs", total=NUM_EPOCHS)
    epoch_progress.update(task_id=taskid, completed=0, description=f"Epoch 1/{NUM_EPOCHS}")
    for epoch in range(NUM_EPOCHS):
        epoch_progress.update(taskid, total=NUM_EPOCHS, advance=1, description=f"Epoch {min(epoch+2, NUM_EPOCHS)}/{NUM_EPOCHS}", refresh=True)

        # Shuffle data and rebatch at the start of each epoch
        train_perm_key = rngs()
        test_perm_key = rngs()
        train_images = jax.random.permutation(train_perm_key, jnp.array(train_data[0]))
        test_images = jax.random.permutation(test_perm_key, jnp.array(test_data[0]))
        train_labels = jax.random.permutation(train_perm_key, jnp.array(train_data[1]))
        test_labels = jax.random.permutation(test_perm_key, jnp.array(test_data[1]))

        # Split data into batches
        train_images = jnp.split(jnp.astype(train_images, jnp.bfloat16) / 256, NUM_TRAIN_BATCHES)
        test_images = jnp.split(jnp.astype(test_images, jnp.bfloat16) / 256, NUM_TEST_BATCHES)
        train_labels = jnp.split(jax.nn.one_hot(train_labels, num_classes=10), NUM_TRAIN_BATCHES)
        test_labels = jnp.split(jax.nn.one_hot(test_labels, num_classes=10), NUM_TEST_BATCHES)

        model, optimizer, train_loss = training_loop(
            train_images,
            train_labels,
            model,
            optimizer,
            writer,
            iteration=epoch * NUM_TRAIN_BATCHES + 1,
            use_sigreg=False,
            rngs=rngs
        )

        test_loss = test_loop(
            test_images, 
            test_labels, 
            model, 
            writer,
            iteration=epoch * NUM_TEST_BATCHES + 1
        )

        epoch_progress.print(
            f"Epoch {epoch+1}/{NUM_EPOCHS} train loss: {train_loss} | test loss: {test_loss}"
        )
        epoch_progress.print("-"*75)

        # Clean data
        del train_images, train_labels, test_images, test_labels
        gc.collect()
    
    epoch_progress.stop_task(taskid)
    writer.flush()
    writer.close()
    
    console.print("\n\n" + "-"*75, style="bold")
    console.print("Classification with SIGREG", style="bold")
    console.print("-"*75, style="bold")

    rngs = nnx.Rngs(21, param=45)
    model = Mamba3Model(cfg, rngs=rngs)
    tx = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(
            learning_rate=optax.warmup_cosine_decay_schedule(
                4e-5, 3e-3,
                warmup_steps=8_000, 
                decay_steps=24_000, 
                end_value=1e-5), 
            b2=0.998
        )
    )
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)

    writer = tensorboard.SummaryWriter(
        Path(TENSORBOARD_LOG_DIR, "sigreg_classification").as_posix()
    )
    iteration = 1
    taskid = epoch_progress.add_task("Epochs")
    epoch_progress.update(task_id=taskid, total=NUM_EPOCHS, completed=0, description=f"Epoch 1/{NUM_EPOCHS}")
    for epoch in range(NUM_EPOCHS):
        # Shuffle data and rebatch at the start of each epoc
        train_perm_key = rngs()
        test_perm_key = rngs()
        train_images = jax.random.permutation(train_perm_key, jnp.array(train_data[0]))
        test_images = jax.random.permutation(test_perm_key, jnp.array(test_data[0]))
        train_labels = jax.random.permutation(train_perm_key, jnp.array(train_data[1]))
        test_labels = jax.random.permutation(test_perm_key, jnp.array(test_data[1]))

        # Split data into batches
        train_images = jnp.split(jnp.astype(train_images, jnp.bfloat16) / 256, NUM_TRAIN_BATCHES)
        test_images = jnp.split(jnp.astype(test_images, jnp.bfloat16) / 256, NUM_TEST_BATCHES)
        train_labels = jnp.split(jax.nn.one_hot(train_labels, num_classes=10), NUM_TRAIN_BATCHES)
        test_labels = jnp.split(jax.nn.one_hot(test_labels, num_classes=10), NUM_TEST_BATCHES)
        
        model, optimizer, train_loss = training_loop(
            train_images,
            train_labels,
            model,
            optimizer,
            writer,
            iteration=epoch * NUM_TRAIN_BATCHES + 1,
            use_sigreg=True,
            rngs=rngs
        )

        test_loss = test_loop(
            test_images, 
            test_labels, 
            model, 
            writer, 
            iteration=epoch * NUM_TEST_BATCHES + 1
        )

        epoch_progress.print(
            f"Epoch {epoch+1}/{NUM_EPOCHS} train loss: {train_loss} | test loss: {test_loss}"
        )
        epoch_progress.print("-"*75)

        # Clean data
        del train_images, train_labels, test_images, test_labels
        gc.collect()

    writer.flush()
    writer.close()

"""
    Compatibility test between mamba3 and sigreg, here we force
    representations from every image to be an isotropic gaussian 
    distribution. The result is a mamba3 encoder that acts as a
    classifier for 
"""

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
)

TENSORBOARD_LOG_DIR = ".tensorboard"

console = Console(width=100)
epoch_progress = Progress(
    TextColumn("[bold]{progress.description[task.description]}"),
    ThickMaterialBar("material"),
    "•",
    "[progress.percentage]{task.percentage:>3.1f}%",
    TimeRemainingColumn(True)
)

class Mamba3Model(nnx.Module):
    def __init__(self, cfg: Mamba3_Config, *, rngs: nnx.Rngs):
        super().__init__()

        self.n_layers = 2 * cfg.num_mamba_layers

        self.x_padding = nnx.Param(
            nnx.initializers.normal()(rngs(), (cfg.hidden_dims,))
        )

        self.in_proj = nnx.Conv(1, 32, (4,4), strides=(4,4), rngs=rngs)

        layers = []
        for i in range(self.n_layers):
            if i % 2 == 0:
                layers.append(Mamba3(cfg, rngs=rngs))
            else:
                layers.append(MLP(cfg.hidden_dims, cfg.mlp_inner_dims, cfg.mlp_act_fn, rngs=rngs))
        self.layers = nnx.List(layers)

        self.out_proj = nnx.Linear(cfg.hidden_dims, 10, rngs=rngs)

    def __call__(self, x: jax.Array):
        x = self.in_proj(x)
        x = x.reshape(x.shape[0], x.shape[1] * x.shape[2], x.shape[3])
        normed_x = self.in_norm(x)
        padding = self.x_padding.value[None,None,:].repeat(x.shape[0], axis=0)
        x = jnp.concatenate([normed_x, padding], axis=1)
        output = jnp.zeros_like(x) + jnp.concatenate(
            [normed_x, self.x_padding.value[None,None,:]], axis=1)
        for i, layer in enumerate(self.layers):
            if i % 2 == 0:
                output = output + self.norm[i](layer(x)[-1])
            else:
                output = output + self.norm[i](layer(x))

        logits = jax.nn.softmax(self.out_proj(output[:,-1]))

        return output, logits

@jax.jit
def simple_loss_fn(model: Mamba3Model, x: jax.Array, label: jax.Array):
    _, logits = model(x)
    return optax.softmax_cross_entropy(logits, label).mean()

@jax.jit
def loss_fn_w_sigreg(model: Mamba3Model, x: jax.Array, label: jax.Array, lam: float = 0.9, *, rngs: nnx.Rngs):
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
                model, image, label, rngs=rngs
            )
        else:
            loss, grads = nnx.value_and_grad(simple_loss_fn)(
                model, image, label
            )

        batch_losses.append(loss)
        writer.scalar("training loss", loss, iteration=iteration)
        iteration += 1
        optimizer.update(model, grads)

    epoch_loss = sum(batch_losses) / len(batch_losses)

    return model, optimizer, epoch_loss

def test_loop(images: jax.Array, labels: jax.Array, model: Mamba3Model, iteration: int = 1):
    batch_losses = []
    for i, batch in enumerate(zip(images, labels)):
        image, label = batch

        loss = simple_loss_fn(model, image, label)

        batch_losses.append(loss)
        writer.scalar("training loss", loss, iteration=iteration)
        iteration += 1

    epoch_loss = sum(batch_losses) / len(batch_losses)

    return model, optimizer, epoch_loss

if __name__ == "__main__":
    cfg = Mamba3_Config(
        hidden_dims=32,
        state_dims=8, 
        heads=4,
        rank_size=4,
        mlp_inner_dims=64,
        num_mamba_layers=2
    )

    train_data = tfds.as_numpy(tfds.load("mnist", split="train", batch_size=-1, as_supervised=True))
    test_data = tfds.as_numpy(tfds.load("mnist", split="test", batch_size=-1, as_supervised=True))

    NUM_TRAIN_BATCHES = train_data[0].shape[0]
    NUM_TEST_BATCHES = test_data[0].shape[0]

    console.print("Data Shapes:")
    console.print(f"train image shape: {train_data[0].shape}")
    console.print(f"train labels shape: {train_data[1].shape}")
    console.print(f"test image shape: {test_data[0].shape}")
    console.print(f"test labels shape: {test_data[1].shape}")

    console.print("-"*50, style="bold")
    console.print("Basic Classification", style="bold")
    console.print("-"*50, style="bold")

    rngs = nnx.Rngs(21, param=45)
    model = Mamba3Model(cfg, rngs=rngs)
    tx = optax.chain(
        optax.adaptive_grad_clip(1.0),
        optax.adamw(
            learning_rate=optax.warmup_cosine_decay_schedule(
                1e-4, 5e-3, 
                warmup_steps=10_000, 
                decay_steps=50_000, 
                end_value=1e-5), 
            b2=0.98
        ),
        #optax.scale(-1)
    )
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)

    writer = tensorboard.SummaryWriter(".logs/basic_classification")
    NUM_EPOCHS = 10
    iteration = 1
    taskid = epoch_progress.add_task("Epochs")
    epoch_progress.update(task_id=taskid, total=NUM_EPOCHS, completed=0, description=f"Epoch 1/{NUM_EPOCHS}")
    for epoch in range(NUM_EPOCHS):
        # Shuffle data and rebatch at the start of each epoch
        train_perm_key = rngs()
        test_perm_key = rngs()
        train_images = jax.random.permutation(train_perm_key, jnp.array(train_data[0]))
        test_images = jax.random.permutation(test_perm_key, jnp.array(test_data[0]))
        train_labels = jax.random.permutation(train_perm_key, jnp.array(train_data[1]))
        test_labels = jax.random.permutation(test_perm_key, jnp.array(test_data[1]))

        # Split data into batches
        train_images = jnp.split(train_images, NUM_TRAIN_BATCHES)
        test_images = jnp.split(test_images, NUM_TEST_BATCHES)
        train_labels = jnp.split(jax.nn.one_hot(train_labels, num_classes=10), NUM_TRAIN_BATCHES)
        test_labels = jnp.split(jax.nn.one_hot(test_labels, num_classes=10), NUM_TEST_BATCHES)

        train_images = jnp.astype(train_images, jnp.bfloat16)
        test_images = jnp.astype(test_images, jnp.bfloat16)

        model, optimizer, train_loss = training_loop(
            train_images,
            train_labels,
            model,
            optimizer,
            writer,
            iteration=epoch * train_data[0].shape[0] + 1,
            use_sigreg=False,
            rngs=rngs
        )

        test_loss = test_loop(
            test_images, 
            test_labels, 
            model, 
            iteration=epoch * train_data[0].shape[0] + 1
        )

        epoch_progress.print(
            f"Epoch {epoch+1}/{NUM_EPOCHS} train loss: {train_loss:.5f} | test loss: {test_loss:.5f}")
        epoch_progress.print("-"*50)

        epoch_progress.update(taskid, total=NUM_EPOCHS, completed=epoch+1, description=f"Epoch {min(epoch+2, NUM_EPOCHS)}/{NUM_EPOCHS}")
    
    epoch_progress.stop_task(taskid)
    writer.close()

    console.print("\n\n" + "-"*50, style="bold")
    console.print("Classification with SIGREG", style="bold")
    console.print("-"*50, style="bold")

    rngs = nnx.Rngs(21, param=45)
    model = Mamba3Model(cfg, rngs=rngs)
    tx = optax.chain(
        optax.adaptive_grad_clip(1.0),
        optax.adamw(
            learning_rate=optax.warmup_cosine_decay_schedule(
                1e-4, 5e-3, 
                warmup_steps=10_000, 
                decay_steps=50_000, 
                end_value=1e-5), 
            b2=0.98
        ),
        #optax.scale(-1)
    )
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)

    writer = tensorboard.SummaryWriter(".logs/sigreg_classification")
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
        train_images = jnp.split(train_images, NUM_TRAIN_BATCHES)
        test_images = jnp.split(test_images, NUM_TEST_BATCHES)
        train_labels = jnp.split(jax.nn.one_hot(train_labels, num_classes=10), NUM_TRAIN_BATCHES)
        test_labels = jnp.split(jax.nn.one_hot(test_labels, num_classes=10), NUM_TEST_BATCHES)

        train_images = jnp.astype(train_images, jnp.bfloat16)
        test_images = jnp.astype(test_images, jnp.bfloat16)
        
        model, optimizer, training_loss = training_loop(
            train_images,
            train_labels,
            model,
            optimizer,
            writer,
            iteration=epoch * train_data[0].shape[0] + 1,
            use_sigreg=True,
            rngs=rngs
        )

        test_loss = test_loop(
            test_images, test_labels, model, writer
        )

    writer.close()

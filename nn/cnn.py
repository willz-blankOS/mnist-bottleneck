from typing import List

import jax
import jax.numpy as jnp
import flax.nnx as nnx

class CNNEncoder(nnx.Module):
    def __init__(
            self,
            bottleneck_len: int,
            bottleneck_dims: int,
            phases: List[int],
            *,
            rngs: nnx.Rngs
        ):
        super().__init__()
        self.bottleneck_len = bottleneck_len
        self.bottleneck_dims = bottleneck_dims

        self.in_proj = nnx.Conv(1, phases[0], (1,1), rngs=rngs)

        layers = []
        layers.append(nnx.Conv(phases[0], phases[0], (1,1), rngs=rngs)) # 28x28
        layers.append(nnx.Conv(phases[0], phases[1], (4,4), rngs=rngs))
        layers.append(nnx.Conv(phases[1], phases[1], (1,1), rngs=rngs))
        layers.append(nnx.Conv(phases[1], phases[2], (3,3), strides=(2,2), rngs=rngs)) # 14x14
        layers.append(nnx.Conv(phases[2], phases[2], (1,1), rngs=rngs))
        layers.append(nnx.Conv(phases[2], phases[3], (2,2), strides=(2,2), rngs=rngs)) # 7x7
        layers.append(nnx.Conv(phases[3], phases[3], (1,1), rngs=rngs))

        norms = []
        for layer in layers:
            norms.append(nnx.BatchNorm(layer.in_features, rngs=rngs))

        self.layers = nnx.List(layers)
        self.norms = nnx.List(norms)

        self.out_proj = nnx.Linear(49 * phases[3], bottleneck_len * bottleneck_dims, rngs=rngs)

    def __call__(self, image: jax.Array):
        x = self.in_proj(image)
        for _, (layer, norm) in enumerate(zip(self.layers, self.norms)):
            x = jax.nn.swish(layer(norm(x)))
        x = x.reshape(x.shape[0], x.shape[1] * x.shape[2] * x.shape[3])
        x = self.out_proj(x)
        x = x.reshape(x.shape[0], self.bottleneck_len, self.bottleneck_dims)
        return x

class CNNDecoder(nnx.Module):
    def __init__(
        self,
        bottleneck_len: int,
        bottleneck_dims: int,
        phases: List[int],
        *,
        rngs: nnx.Rngs
    ):
        super().__init__()
        self.bottleneck_len = bottleneck_len
        self.bottleneck_dims = bottleneck_dims
        self.phases = phases

        self.in_proj = nnx.Linear(bottleneck_dims, bottleneck_dims, rngs=rngs)
        self.depthwise_proj = nnx.Conv(bottleneck_len, 49, kernel_size=(1,), rngs=rngs)

        layers = []
        layers.append(nnx.Conv(bottleneck_dims, bottleneck_dims, (2,2), rngs=rngs))
        layers.append(nnx.Conv(bottleneck_dims, bottleneck_dims, (1,1), rngs=rngs))
        layers.append(nnx.Conv(bottleneck_dims, phases[0], (2,2), rngs=rngs))
        layers.append(nnx.Conv(phases[0], phases[0], (1,1), rngs=rngs))
        layers.append(nnx.ConvTranspose(phases[0], phases[1], (1,1), strides=(2,2), rngs=rngs)) # 14x14
        layers.append(nnx.Conv(phases[1], phases[1], (3,3), rngs=rngs))
        layers.append(nnx.Conv(phases[1], phases[2], (1,1), rngs=rngs))
        layers.append(nnx.Conv(phases[2], phases[2], (3,3), rngs=rngs))
        layers.append(nnx.Conv(phases[2], phases[2], (1,1), rngs=rngs))
        layers.append(nnx.ConvTranspose(phases[2], phases[3], (1,1), strides=(2,2), rngs=rngs)) # 28x28
        layers.append(nnx.Conv(phases[3], phases[3], (7,7), rngs=rngs))
        layers.append(nnx.Conv(phases[3], phases[3], (1,1), rngs=rngs))
        layers.append(nnx.Conv(phases[3], phases[3], (2,2), rngs=rngs))

        norms = []
        for layer in layers:
            norms.append(nnx.BatchNorm(layer.in_features, rngs=rngs))

        self.layers = nnx.List(layers)
        self.norms = nnx.List(norms)

        self.out_proj = nnx.Conv(phases[3], 1, (1,1), rngs=rngs)

    def __call__(self, bottleneck: jax.Array):
        x = self.in_proj(bottleneck)
        x = self.depthwise_proj(x.transpose(0, 2, 1)).transpose(0, 2, 1)
        x = jnp.split(x, 7, axis=1) # List[(B, 7, D)] x 7
        x = jnp.stack(x, axis=2) # (B, 7, 7, D)

        for _, (layer, norm) in enumerate(zip(self.layers, self.norms)):
            x = jax.nn.swish(layer(norm(x)))

        x = self.out_proj(x)
        x = jax.nn.sigmoid(x)
        return x


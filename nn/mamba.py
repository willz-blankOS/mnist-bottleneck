import jax
import jax.numpy as jnp
import flax.nnx as nnx

from mamba3.mamba3 import Mamba3, Mamba3_Config
from mamba3.nn.linear import MLP
from mamba3.nn.norm import RMSNorm

class Mamba3Encoder(nnx.Module):
    def __init__(
            self, 
            cfg: Mamba3_Config, 
            bottleneck_len: int, 
            bottleneck_dims: int, 
            *, 
            rngs: nnx.Rngs
        ):
        super().__init__()

        self.hidden_dims = cfg.hidden_dims
        self.mlp_inner_dims = cfg.mlp_inner_dims
        self.bottleneck_len = bottleneck_len
        self.bottleneck_dims = bottleneck_dims
        self.num_mamba_layers = cfg.num_mamba_layers

        self.padding = nnx.Param(
            nnx.initializers.normal()(rngs(), (bottleneck_len, cfg.hidden_dims,))
        )

        self.in_proj = nnx.Conv(1, cfg.hidden_dims, (4,4), strides=(4,4), rngs=rngs)

        norms = []
        layers = []
        for _ in range(self.num_mamba_layers):
            layers.append(Mamba3(cfg, rngs=rngs))
            layers.append(MLP(cfg.hidden_dims, cfg.mlp_inner_dims, cfg.mlp_act_fn, rngs=rngs))

        for _ in range(len(layers)):
            norms.append(RMSNorm(cfg.hidden_dims, rngs=rngs))

        self.layers = nnx.List(layers)
        self.norms = nnx.List(norms)

        self.out_proj = nnx.Linear(cfg.hidden_dims, bottleneck_dims, rngs=rngs)

    def _prefill_image(self, image: jax.Array):
        patches = self.in_proj(image)
        B, H, W, C = patches.shape
        x = patches.reshape(B, H * W, C)
        return x

    def __call__(self, image: jax.Array):
        x = self._prefill_image(image)
        padding = self.padding.get_value()[None,:].repeat(x.shape[0], axis=0)
        x = jnp.concatenate([x, padding], axis=1)
        for _, (layer, norm) in enumerate(zip(self.layers, self.norms)):
            if type(layer) == Mamba3:
                x = x + layer(norm(x))[1]
            else:
                x = x + layer(norm(x))
        bottleneck = self.out_proj(x[:,-self.bottleneck_len:])
        return bottleneck

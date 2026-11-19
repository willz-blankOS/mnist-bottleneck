import jax
import jax.numpy as jnp
import flax.nnx as nnx

from rich.progress import (
    Progress,
    ProgressColumn,
    TextColumn,
    Task
)
from rich.style import Style
from rich.text import Text

class ThickMaterialBar(ProgressColumn):
    def __init__(
            self, 
            bar_width: int = 40,
            track_color: str = "grey23",
            bar_color: str = "#c9c9c9",
    ):
        super().__init__()
        self.bar_width = bar_width
        self.track_style = Style(color=track_color)
        self.bar_style = Style(color=bar_color)

    def render(self, task: Task) -> Text:
        # Indeterminate pulse animation (Material linear loader style)
        if task.total is None:
            bar = Text("█" * self.bar_width, style=self.track_style)
            pulse_width = max(4, self.bar_width // 4)
            # Calculate sweeping position based on elapsed time
            pos = int((task.elapsed or 0) * 25) % (self.bar_width + pulse_width) - pulse_width
            start = max(0, pos)
            end = min(self.bar_width, pos + pulse_width)
            if end > start:
                bar.stylize(self.bar_style, start, end)
            return bar

        # Determinate fill when total is known
        completed = min(max(0.0, task.completed / task.total), 1.0)
        filled = int(completed * self.bar_width)
        bar = Text()
        bar.append("█" * filled, style=self.bar_style)
        bar.append("█" * (self.bar_width - filled), style=self.track_style)
        return bar


def sigreg(x: jax.Array, num_slices: int = 256, *, rngs: nnx.Rngs):
    A = jax.random.normal(rngs(), (x.shape[2], num_slices))
    A /= jnp.linalg.norm(A, axis=1)[...,None]
    A = A[None,:].repeat(x.shape[0], axis=0)

    t = jnp.linspace(-5, 5, 17)
    exp_f = jnp.exp(-0.5 * t**2)
    x_t = (x @ A)[:,:,:,None] * t[None,None,None,:].repeat(x.shape[0], axis=0)
    ecf = jnp.exp(1j * x_t).mean(1)
    ecf = ecf.mean(1)

    err = jnp.abs(ecf - exp_f)**2 * exp_f
    return jnp.trapezoid(err, t, axis=1) * x.shape[1]

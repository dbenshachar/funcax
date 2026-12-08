import jax
import jax.numpy as jnp

from funcax.types import Array, ParamTree
from funcax.functional import identity as identity_fn, linear as linear_fn, convolution as convolution_fn, layer_norm as layer_norm_fn

from funcax.nn.module_cls import module, parameter

from typing import Callable, Sequence

@module
def identity():
    def apply(x: Array):
        return identity_fn(x)

    return apply

@module
def activation(activation: Callable[[Array], Array]):
    def apply(x: Array):
        return activation(x)

    return apply

@module
def linear(dim: int):
    weight_init = jax.nn.initializers.lecun_normal()

    def apply(x: Array):
        W = parameter((x.shape[-1], dim), init_fn=weight_init)
        b = parameter((dim,), init_fn=jax.nn.initializers.zeros)
        return linear_fn(x, W, b)

    return apply

@module
def sequential(*modules):
    def apply(x: Array):
        for fn in modules:
            x = fn(x)
        return x

    return apply

@module
def mlp(dim: int, activation_fn: Callable[[Array], Array], hidden_dim: int | None = None):
    if hidden_dim is None:
        hidden_dim = dim

    def apply(x: Array):
        fn = sequential(linear(hidden_dim), activation_fn, linear(dim))
        out = fn(x)
        return out

    return apply

@module
def convolution(
    channels: int,
    kernel_shape: Sequence[int],
    strides: Sequence[int] | None = None,
    padding: str = "SAME",
):
    kernel_shape = tuple(kernel_shape)
    strides = (1,) * len(kernel_shape) if strides is None else tuple(strides)

    def apply(x: Array):
        W = parameter((channels, x.shape[1], *kernel_shape))
        b = parameter((channels,), init_fn=jax.nn.initializers.zeros)
        return convolution_fn(x, W, b, strides, padding)

    return apply

@module
def layer_norm():
    def apply(x: Array):
        dim = x.shape[-1]
        gamma = parameter((dim,), init_fn=jax.nn.initializers.ones,)
        beta = parameter((dim,), init_fn=jax.nn.initializers.zeros,)
        return layer_norm_fn(x, gamma, beta)

    return apply

@module
def glu(activation: Callable[[Array], Array]):
    def apply(x: Array):
        out = linear(x.shape[-1] * 2)(x)
        out, gate = jnp.split(out, 2, axis=-1)
        return out * activation(gate)

    return apply

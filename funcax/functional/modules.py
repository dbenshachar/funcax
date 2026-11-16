import jax
import jax.numpy as jnp

from funcax.functional.activation import sigmoid, tanh
from funcax.types import Array, ParamTree

def identity(x: Array):
    return x

def linear(x: Array, W: Array, b: Array):
    return x @ W + b

def convolution(
    x: Array,
    W: Array,
    b: Array,
    strides: tuple[int, ...],
    padding: str = "SAME",
):
    n = W.ndim - 2

    out = jax.lax.conv_general_dilated(
        x,
        W,
        strides,
        padding,
    )

    bias = b.reshape((1, -1) + (1,) * n)
    return out + bias
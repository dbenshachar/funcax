import jax.numpy as jnp

from funcax.types import Array, ParamTree

def embedding(x: Array, embed: Array):
    return jnp.take(embed, x, axis=0)

def sinusoidal_embedding(x: Array):
    seq_len, dim = x.shape[-2], x.shape[-1]
    pos = jnp.arange(seq_len)[:, None]
    inv_freq = 10000.0 ** (-jnp.arange(0, dim, 2) / dim)
    angles = pos * inv_freq[None, :]
    pe = jnp.stack([jnp.sin(angles), jnp.cos(angles)], axis=-1).reshape(seq_len, dim)
    return x + pe

def rotary_embedding(x: Array):
    seq_len, dim = x.shape[-2], x.shape[-1]
    pos = jnp.arange(seq_len)[:, None]
    inv_freq = 10000.0 ** (-jnp.arange(0, dim, 2) / dim)
    angles = pos * inv_freq[None, :]
    cos, sin = jnp.cos(angles), jnp.sin(angles)
    x1, x2 = jnp.split(x, 2, axis=-1)
    return jnp.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)
import jax.numpy as jnp

from funcax.functional import attn
from funcax.nn.modules import linear, mlp, layer_norm, module

from funcax.types import Array
from typing import Callable

def split_heads(x: Array, attn_heads: int, head_dim: int):
    return x.reshape(*x.shape[:-2], x.shape[-2], attn_heads, head_dim).swapaxes(-3, -2)

def merge_heads(x: Array, hidden_dim: int):
    x = x.swapaxes(-3, -2)
    return x.reshape(*x.shape[:-2], hidden_dim)

@module
def self_attention(
        hidden_dim: int,
        attn_heads: int,
        activation: Callable[[Array], Array],
        hidden_scale: int = 1,
        head_split_callback: None | Callable[[Array], Array] = None):

    head_dim = hidden_dim // attn_heads

    def apply(x: Array, mask: Array | None):
        out = linear(hidden_dim * 3)(x)
        out = layer_norm()(x)

        q, k, v = jnp.split(out, 3, axis=-1)
        q, k, v = map(lambda x: split_heads(x, attn_heads, head_dim), (q, k, v))
        if head_split_callback is not None:
            q, k = head_split_callback(q), head_split_callback(k)

        if mask is None:
            seq_len = x.shape[-2]
            mask = jnp.tril(jnp.ones((seq_len, seq_len), dtype=bool))

        out = attn(q, k, v, mask)
        out = merge_heads(out, hidden_dim)
        out = mlp(hidden_dim, activation, hidden_dim * hidden_scale)(out)
        return out
        
    return apply

@module
def cross_attention(
        hidden_dim: int,
        attn_heads: int,
        activation: Callable[[Array], Array],
        hidden_scale: int = 1):
    head_dim = hidden_dim // attn_heads

    def apply(q: Array, kv: Array, mask: Array | None = None,
            head_split_callback: None | Callable[[Array], Array] = None):
        q = linear(hidden_dim)(q)
        k, v = jnp.split(linear(hidden_dim * 2)(kv), 2, axis=-1)
        q, k, v = layer_norm()(q), layer_norm()(k), layer_norm()(v)

        q, k, v = map(lambda x: split_heads(x, attn_heads, head_dim), (q, k, v))
        if head_split_callback is not None:
            q, k = head_split_callback(q), head_split_callback(k)

        if mask is None:
            mask = jnp.ones((q.shape[-2], k.shape[-2]), dtype=bool)

        out = attn(q, k, v, mask)
        out = merge_heads(out, hidden_dim)
        out = mlp(hidden_dim, activation, hidden_dim * hidden_scale)(out)
        return out
        
    return apply
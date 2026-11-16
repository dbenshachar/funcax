import jax
import jax.numpy as jnp

from funcax.nn import module, glu, self_attention, embedding, linear, convolution, parameter
from funcax.functional import gelu, rotary_embedding
from funcax.types import Array

from typing import Callable
from math import prod

@module
def transformer_layer(
        embed_dim: int,
        attn_heads: int = 8, hidden_scale: int = 1,
        activation_factory: Callable[[Array], Array] = lambda x: glu(gelu)(x),
        head_split_callback: None | Callable[[Array], Array] = None):

    def apply(x: Array, mask: Array | None):
        out = self_attention(embed_dim, attn_heads, activation_factory, hidden_scale, head_split_callback)(x, mask)
        return out

    return apply

@module
def nlp_transformer(
        vocab: int,
        embed_dim: int,
        layers: int,
        out_dim: int | None = None,
        attn_heads: int = 8,
        hidden_scale: int = 1,
        activation_factory: Callable[[Array], Array] = lambda x: glu(gelu)(x)):
    if out_dim is None:
        out_dim = vocab
    
    def apply(x: Array, mask: Array | None = None):
        out = embedding(vocab, embed_dim)(x)
        for _ in range(layers):
            out = transformer_layer(embed_dim, attn_heads, hidden_scale, activation_factory, rotary_embedding)(out, mask)

        out = linear(out_dim)(out)
        return out

    return apply

@module
def patch_embedding(
        img_size: int | tuple[int, ...], 
        patch_size: int | tuple[int, ...], 
        embed_dim: int, 
        ndim: int):
    patch_size = (patch_size,) * ndim if isinstance(patch_size, int) else tuple(patch_size)
    img_size = (img_size,) * ndim if isinstance(img_size, int) else tuple(img_size)
    num_patches = prod(int(s / p) for s, p in zip(img_size, patch_size))

    def apply(x: Array):
        cls_token = parameter((1, 1, embed_dim), jax.nn.initializers.zeros)
        pos_embed = parameter((1, num_patches + 1, embed_dim), jax.nn.initializers.zeros)

        out = convolution(embed_dim, patch_size, patch_size, "VALID")(x)
        out = out.reshape(out.shape[0], embed_dim, -1)
        out = jnp.swapaxes(out, 1, 2)
        cls_tokens = jnp.broadcast_to(cls_token, (out.shape[0], 1, embed_dim))
        out = jnp.concatenate([out, cls_tokens], axis=1)
        return out + pos_embed

    return apply

@module
def vision_transformer(
        img_size: int | tuple[int, ...], 
        patch_size: int | tuple[int, ...],
        embed_dim: int,
        layers: int,
        out_dim: int | None = None,
        attn_heads: int = 8,
        hidden_scale: int = 1,
        ndim: int = 2,
        activation_factory: Callable[[Array], Array] = lambda x: glu(gelu)(x)):
    if out_dim is None:
        out_dim = embed_dim
    
    def apply(x: Array, mask: Array | None = None):
        out = patch_embedding(img_size, patch_size, embed_dim, ndim)(x)
        for _ in range(layers):
            out = transformer_layer(embed_dim, attn_heads, hidden_scale, activation_factory, None)(out, mask)

        out = linear(out_dim)(out)
        return out

    return apply
import jax.numpy as jnp

from funcax.types import Array, ParamTree
from funcax.nn.attention import make_self_attention
from funcax.nn.modules import make_activation, make_convolution, make_linear
from funcax.functional.activation import gelu
from funcax.nn.embedding import make_embedding, make_rotary_embedding

from typing import Callable
from math import prod

def make_geglu(dim: int):
    linear_apply, linear_init = make_linear(dim, dim * 2)
    gelu_apply, gelu_init = make_activation(gelu)

    def apply(params: ParamTree, array: Array):
        out, gate = jnp.split(linear_apply(params.children.linear, array), 2, axis=-1)
        return out * gelu_apply(params.children.gelu, gate)

    def init(key: Array):
        params = ParamTree()
        key, params.children.linear = linear_init(key)
        key, params.children.gelu = gelu_init(key)
        return key, params

    return apply, init

def make_transformer_layer(embed_dim: int, attn_heads: int, hidden_scale: int):
    attn_apply, attn_init = make_self_attention(lambda: make_geglu(embed_dim * hidden_scale), embed_dim, attn_heads, embed_dim, hidden_scale)

    def apply(params: ParamTree, array: Array,
            mask: Array | None, head_split_callback: None | Callable[[Array], Array]):
        out = attn_apply(params.children.attn, array, mask=mask, head_split_callback=head_split_callback)
        return out + array

    def init(key: Array):
        params = ParamTree()
        key, params.children.attn = attn_init(key)
        return key, params

    return apply, init

def make_nlp_transformer(vocab:int, embed_dim: int, layers: int, attn_heads: int, hidden_scale: int):
    embed_apply, embed_init = make_embedding(vocab, embed_dim)
    rope_apply, rope_init = make_rotary_embedding()
    out_apply, out_init = make_linear(embed_dim, embed_dim)
    layer_apply, layer_init = make_transformer_layer(embed_dim, attn_heads, hidden_scale)

    def apply(params: ParamTree, array: Array, mask: Array | None = None):
        out = embed_apply(params.children.embed, array)
        for layer in range(layers):
            layer_params = getattr(params.children, f"attn_layer_{layer}")
            out = layer_apply(
                layer_params,
                out,
                mask=mask,
                head_split_callback=lambda array: rope_apply(params.children.rope, array)
            )

        out = out_apply(params.children.out, out)
        return out

    def init(key: Array):
        params = ParamTree()
        key, params.children.embed = embed_init(key)
        key, params.children.rope = rope_init(key)
        key, params.children.out = out_init(key)
        for layer in range(layers):
            key, layer_params = layer_init(key)
            setattr(params.children, f"attn_layer_{layer}", layer_params)

        return key, params

    return apply, init

def make_patch_embedding(img_size: int | tuple[int, ...], patch_size: int | tuple[int, ...], channels: int, embed_dim: int, ndim: int):
    patch_size = (patch_size,) * ndim if isinstance(patch_size, int) else tuple(patch_size)
    img_size = (img_size,) * ndim if isinstance(img_size, int) else tuple(img_size)
    num_patches = prod(int(s / p) for s, p in zip(img_size, patch_size))

    proj_apply, proj_init = make_convolution(
        channels,
        embed_dim,
        patch_size,
        strides=patch_size,
        padding="VALID",
    )

    def apply(params: ParamTree, array: Array):
        out = proj_apply(params.children.proj, array)
        out = out.reshape(out.shape[0], embed_dim, -1)
        out = jnp.swapaxes(out, 1, 2)
        cls_tokens = jnp.broadcast_to(params.cls_token, (out.shape[0], 1, embed_dim))
        out = jnp.concatenate([out, cls_tokens], axis=1)
        return out + params.pos_embed

    def init(key: Array):
        params = ParamTree()
        key, params.children.proj = proj_init(key)
        params.cls_token = jnp.zeros((1, 1, embed_dim))
        params.pos_embed = jnp.zeros((1, num_patches + 1, embed_dim))
        return key, params

    return apply, init

def make_vision_transformer(img_size: int | tuple[int, ...], patch_size: int | tuple[int, ...], channels: int, embed_dim: int, ndim: int, layers: int, attn_heads: int, hidden_scale: int):
    patch_apply, patch_init = make_patch_embedding(img_size, patch_size, channels, embed_dim, ndim)
    out_apply, out_init = make_linear(embed_dim, embed_dim)
    layer_apply, layer_init = make_transformer_layer(embed_dim, attn_heads, hidden_scale)

    def apply(params: ParamTree, array: Array):
        out = patch_apply(params.children.patch, array)
        for layer in range(layers):
            layer_params = getattr(params.children, f"attn_layer_{layer}")
            out = layer_apply(
                layer_params,
                out,
                mask=None,
                head_split_callback=None,
            )
        out = out_apply(params.children.out, out)

        return out

    def init(key: Array):
        params = ParamTree()
        key, params.children.patch = patch_init(key)
        key, params.children.out = out_init(key)
        for layer in range(layers):
            key, layer_params = layer_init(key)
            setattr(params.children, f"attn_layer_{layer}", layer_params)
        return key, params

    return apply, init
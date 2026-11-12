import jax.numpy as jnp

from funcax.types import Array, ParamTree
from funcax.nn.attention import make_self_attention
from funcax.nn.modules import make_activation, make_mlp, make_linear
from funcax.functional.activation import gelu
from funcax.nn.embedding import make_embedding, make_rotary_embedding

from typing import Callable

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
    out_apply, out_init = make_linear(embed_dim, vocab)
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
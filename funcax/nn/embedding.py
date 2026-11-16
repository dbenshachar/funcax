import jax

from funcax.functional import embedding as embedding_fn
from funcax.types import Array
from funcax.nn import module, parameter

@module
def embedding(num_embeddings: int, embedding_dim: int):
    def apply(x: Array):
        embed = parameter((num_embeddings, embedding_dim), init_fn=jax.nn.initializers.normal(stddev=0.02))
        return embedding_fn(x, embed)

    return apply
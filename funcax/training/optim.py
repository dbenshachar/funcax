import jax
import jax.numpy as jnp

from funcax.types import ParamTree

def init_sgd(_: ParamTree, lr: float):
    def optim_step(grads, state):
        updates = jax.tree.map(lambda g: -lr * g, grads)
        return updates, state

    return None, optim_step


def init_adam(
    params: ParamTree,
    lr: float,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8
):
    b1, b2 = betas

    m = jax.tree.map(jnp.zeros_like, params)
    v = jax.tree.map(jnp.zeros_like, params)
    state = (m, v, jnp.array(0))

    def optim_step(grads, state):
        m, v, t = state
        t = t + 1

        m = jax.tree.map(lambda m, g: b1 * m + (1 - b1) * g, m, grads)
        v = jax.tree.map(lambda v, g: b2 * v + (1 - b2) * g**2, v, grads)

        m_hat = jax.tree.map(lambda m: m / (1 - b1**t), m)
        v_hat = jax.tree.map(lambda v: v / (1 - b2**t), v)

        updates = jax.tree.map(
            lambda m, v: -lr * m / (jnp.sqrt(v) + eps),
            m_hat, v_hat
        )

        return updates, (m, v, t)

    return state, optim_step
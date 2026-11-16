import jax
import jax.numpy as jnp

from funcax.types import ParamTree, Array

from typing import Callable, Concatenate, Any

def apply_grads(params: ParamTree, updates: Any) -> ParamTree:
    return jax.tree.map(lambda p, u: p + u, params, updates)

def train_fn(
    forward: Callable,
    loss_callback: Callable[[Array, Array], Array],
    optim_step: Callable
):
    def loss_fn(params: ParamTree, features: Array, target: Array, *args, **kwargs):
        pred = forward(params, features, *args, **kwargs)
        return loss_callback(pred, target)

    @jax.jit
    def apply_fn(params: ParamTree, optim_state: Any,
                 features: Array, target: Array, *args, **kwargs):
        loss, grads = jax.value_and_grad(loss_fn)(
            params, features, target, *args, **kwargs
        )

        updates, optim_state = optim_step(grads, optim_state)
        params = apply_grads(params, updates)

        return params, optim_state, loss

    return apply_fn
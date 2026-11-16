import jax.numpy as jnp

from funcax.types import Array


def mse_loss(pred: Array, target: Array):
    return (pred - target) ** 2


def binary_cross_entropy_loss(pred: Array, target: Array):
    return -(target * jnp.log(pred) + (1 - target) * jnp.log(1 - pred))


def cross_entropy_loss(pred: Array, target: Array):
    return -jnp.log(pred[target])


def pairwise_logistic_loss(pred: Array, target: Array):
    pred_diff = pred[:, None, :] - pred[None, :, :]
    target_diff = target[:, None, :] - target[None, :, :]

    comparable_pairs = (
        jnp.triu(jnp.ones(target_diff.shape[:2], dtype=bool), k=1)[..., None]
        & (target_diff != 0)
    )

    preferred_direction = jnp.sign(target_diff)
    pair_losses = jnp.logaddexp(0.0, -preferred_direction * pred_diff)

    pair_count = jnp.sum(comparable_pairs)
    total_loss = jnp.sum(jnp.where(comparable_pairs, pair_losses, 0.0))
    return total_loss / jnp.maximum(pair_count, 1)
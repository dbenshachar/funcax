import jax
import jax.numpy as jnp
from funcax.types.array_types import Array

from typing import Callable, Sequence
from prettytable import PrettyTable
from pathlib import Path
import pickle

class ChildrenParams:
    def __init__(self, params: "ParamTree"):
        object.__setattr__(self, "params", params)

    def __setattr__(self, name: str, value: "ParamTree") -> None:
        self.params[name] = value

    def __getattr__(self, name: str) -> "ParamTree":
        try:
            child = self.params[name]
        except KeyError:
            raise AttributeError(f"'ParamTree' has no child named {name}")

        if not isinstance(child, ParamTree):
            raise AttributeError(f"{name} is a parameter not a child ParamTree")

        return child

@jax.tree_util.register_pytree_node_class
class ParamTree(dict):
    def __init__(self):
        super().__init__()
        object.__setattr__(self, "training", True)

    @property
    def children(self):
        return ChildrenParams(self)

    def __getattr__(self, key: str) -> Array:
        try:
            return self[key]
        except KeyError:
            raise AttributeError(f"'ParamTree' object has no attribute '{key}'")

    def __setattr__(self, name: str, value: Array) -> None:
        if name == "training":
            object.__setattr__(self, name, value)
        else:
            self[name] = value

    def tree_flatten(self):
        keys = tuple(self.keys())
        values = tuple(self[key] for key in keys)
        return values, (keys, self.training)

    @classmethod
    def tree_unflatten(cls, aux_data, values):
        keys, training = aux_data
        params = cls()
        object.__setattr__(params, "training", training)
        params.update(zip(keys, values))
        return params

    def param(self, name: str, key: jax.Array, init: Callable[[jax.Array], Array]) -> Array:
        if name not in self:
            self[name] = init(key)
        return self[name]

    @property
    def param_count(self):
        return sum(
            int(param.size) for param in jax.tree_util.tree_leaves(self)
        )


    def display_params(self):
        table = PrettyTable()
        table.field_names = [
            "Layer",
            "Parameters",
            "Sub-layers",
            "Own count",
            "Total count",
        ]
        table.align = "l"

        def visit(tree: "ParamTree", name: str, depth: int):
            parameters = []
            own_count = 0
            sublayers = []

            for key, value in tree.items():
                if isinstance(value, ParamTree):
                    sublayers.append(key)
                else:
                    shape = tuple(value.shape)
                    count = int(value.size)
                    parameters.append(f"{key}: {shape}")
                    own_count += count

            table.add_row([
                f"{'  ' * depth}{name}",
                "\n".join(parameters) or "—",
                ", ".join(sublayers) or "—",
                f"{own_count:,}",
                f"{tree.param_count:,}",
            ])

            for key, value in tree.items():
                if isinstance(value, ParamTree):
                    visit(value, key, depth + 1)

        visit(self, "model", 0)
        print(table)

    def export_params(self, dest: str):
        path = Path(dest)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as file:
            pickle.dump(jax.device_get(self), file, protocol=pickle.HIGHEST_PROTOCOL)
        return path

def load_params(path: str) -> ParamTree:
    with open(path, 'rb') as file:
        params: ParamTree = pickle.load(file)
    return params

def make_param(key: Array, shape: Sequence[int], std: float | None = None):
    key, k = jax.random.split(key)
    scale = 1.0 / jnp.sqrt(shape[0]) if std is None else std
    param = jax.random.normal(k, shape) * scale
    return key, param
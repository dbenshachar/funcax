import contextvars
from dataclasses import dataclass, field
from functools import wraps
from typing import Any, Callable, Iterator, Literal

import jax

from funcax.types import ParamTree


Initializer = Callable[[jax.Array, tuple[int, ...]], jax.Array]


@dataclass
class _Frame:
    tree: ParamTree
    path: tuple[str, ...]
    parameter_index: int = 0
    module_index: int = 0


@dataclass
class _Context:
    mode: Literal["init", "apply"]
    key: jax.Array | None
    frames: list[_Frame] = field(default_factory=list)


_context: contextvars.ContextVar[_Context | None] = contextvars.ContextVar(
    "funcax_context",
    default=None,
)
_default_initializer = jax.nn.initializers.lecun_normal()


def parameter(
    shape: tuple[int, ...],
    init_fn: Initializer = _default_initializer,
):
    """Create a parameter during init, or retrieve it during apply."""
    ctx = _context.get()
    if ctx is None or not ctx.frames:
        raise RuntimeError("parameter() must be called from inside a Module")

    frame = ctx.frames[-1]
    name = f"param_{frame.parameter_index}"
    frame.parameter_index += 1

    if ctx.mode == "init":
        if ctx.key is None:
            raise RuntimeError("Module.init() requires a JAX random key")

        ctx.key, subkey = jax.random.split(ctx.key)
        value = init_fn(subkey, tuple(shape))
        if callable(value):
            raise TypeError(
                "The parameter initializer returned a function instead of an array. "
                "Pass an initialized factory such as "
                "jax.nn.initializers.lecun_normal(), not lecun_normal."
            )
        frame.tree[name] = value
        return value

    try:
        return frame.tree[name]
    except KeyError as error:
        location = "/".join(frame.path)
        raise RuntimeError(
            f"Parameter {location}/{name} was requested during apply but was not "
            "created during init. The module must take the same parameter-creating "
            "path in init() and apply()."
        ) from error


class Module:
    """A callable module that owns top-level init and apply entry points."""

    def __init__(self, apply_fn: Callable[..., Any], name: str):
        if not callable(apply_fn):
            raise TypeError(f"@module function {name!r} must return a callable")
        self._apply_fn = apply_fn
        self.name = name

    def __call__(self, *args, **kwargs):
        """Call this module from another module's forward function."""
        ctx = _context.get()
        if ctx is None or not ctx.frames:
            raise RuntimeError(
                f"{self.name} is a Module, not an initialized function. Call "
                f"{self.name}.init(key, ...) and then "
                f"{self.name}.apply(params, ...)."
            )

        parent = ctx.frames[-1]
        child_name = f"{self.name}_{parent.module_index}"
        parent.module_index += 1

        if ctx.mode == "init":
            child_tree = ParamTree()
            parent.tree[child_name] = child_tree
        else:
            try:
                child_tree = parent.tree[child_name]
            except KeyError as error:
                location = "/".join(parent.path)
                raise RuntimeError(
                    f"Module {location}/{child_name} was called during apply but "
                    "was not called during init. Module call order must match."
                ) from error
            if not isinstance(child_tree, ParamTree):
                raise TypeError(f"Expected {child_name!r} to contain a ParamTree")

        frame = _Frame(child_tree, (*parent.path, child_name))
        ctx.frames.append(frame)
        try:
            return self._apply_fn(*args, **kwargs)
        finally:
            ctx.frames.pop()

    def _run(self, mode: Literal["init", "apply"], tree: ParamTree, key, *args, **kwargs):
        if _context.get() is not None:
            raise RuntimeError(
                f"Cannot call {self.name}.{mode}() from inside another module. "
                f"Call {self.name}(...) there instead."
            )

        ctx = _Context(mode=mode, key=key)
        ctx.frames.append(_Frame(tree, (self.name,)))
        token = _context.set(ctx)
        try:
            output = self._apply_fn(*args, **kwargs)
            return output, ctx.key
        finally:
            _context.reset(token)

    def init(self, key: jax.Array, *sample_args, **sample_kwargs) -> ParamTree:
        """Initialize parameters by running one sample forward pass."""
        tree = ParamTree()
        self._run("init", tree, key, *sample_args, **sample_kwargs)
        return tree

    def apply(self, params: ParamTree, *args, **kwargs):
        """Run the module with an initialized parameter tree."""
        output, _ = self._run("apply", params, None, *args, **kwargs)
        return output

    def __iter__(self) -> Iterator[Callable[..., Any]]:
        """Support the existing ``apply, init = module(...)`` convention."""
        yield self.apply
        yield self.init


def module(fn):
    """Turn a function factory into a composable :class:`Module`."""
    @wraps(fn)
    def wrapper(*args, **kwargs):
        return Module(fn(*args, **kwargs), name=fn.__name__)

    return wrapper

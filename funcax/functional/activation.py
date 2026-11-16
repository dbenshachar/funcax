import jax

from funcax.types import Array, ParamTree
        
def relu(x: Array):
    return jax.nn.relu(x)

def gelu(x: Array):
    return jax.nn.gelu(x)

def silu(x: Array):
    return jax.nn.gelu(x)

def tanh(x: Array):
    return jax.nn.tanh(x)

def sigmoid(x: Array):
    return jax.nn.sigmoid(x)

def softmax(x: Array):
    return jax.nn.softmax(x)
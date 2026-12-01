"""Descriptor and indexing helpers shared by the Triton kernels."""
import torch
import triton
import triton.language as tl


def _supports_host_descriptor():
    # Query hardware at execution time; importing monarch_rt needs no CUDA context.
    return torch.cuda.get_device_capability()[0] >= 9

@triton.jit
def _maybe_make_tensor_desc(desc_or_ptr, shape, strides, block_shape):
    if isinstance(desc_or_ptr, tl.tensor_descriptor):
        return desc_or_ptr
    else:
        return tl.make_tensor_descriptor(desc_or_ptr, shape, strides, block_shape)

@triton.jit
def _min(a, b):
    return a if a < b else b

@triton.jit
def _max(a, b):
    return a if a > b else b

"""Shared permutations between video tokens and Monarch blocks."""
from einops import rearrange

def _get_rearrange_fns(x, f_tied, h_reduce, w_reduce, h, w):
    b, _, nh, d = x.shape
    def rearrange_fn(x):
        x = x.view(b, -1, f_tied, h_reduce, h // h_reduce, w_reduce, w // w_reduce, nh, d)
        return rearrange(x, 'b a f c i e j h d -> b (a c e) (f i) j h d')
    def return_fn(x):
        return rearrange(x, 'b (a c e) (f i) j h d -> b (a f c i e j) h d', c=h_reduce, e=w_reduce, f=f_tied)
    return rearrange_fn, return_fn

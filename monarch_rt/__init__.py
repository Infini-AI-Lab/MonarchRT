"""MonarchAttention operators, independent of the Wan video models."""
from .attention import monarch_attn, monarch_attn_with_kv_cache

__all__ = ["monarch_attn", "monarch_attn_with_kv_cache"]

"""Checks for the standalone attention package's import contract."""
import os
from pathlib import Path
import subprocess
import sys
import unittest


class PackageImportTest(unittest.TestCase):
    def test_import_without_wan_or_cuda_initialization(self):
        script = """
import sys
from unittest.mock import patch
import torch
import triton

with patch.object(torch.cuda, '_lazy_init', side_effect=AssertionError('CUDA initialized during import')):
    from monarch_rt import monarch_attn, monarch_attn_with_kv_cache

assert callable(monarch_attn) and callable(monarch_attn_with_kv_cache)
assert not torch.cuda.is_initialized()
assert triton.runtime.driver._active is None
assert not any(name == 'wan' or name.startswith('wan.') for name in sys.modules)
"""
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=Path(__file__).resolve().parents[1],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

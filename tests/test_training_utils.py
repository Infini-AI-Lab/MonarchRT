import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import save_file

from utils.checkpoint import load_generator_state
from utils.dataset import cycle
from utils.training import gradient_accumulation_steps


class TrainingUtilitiesTest(unittest.TestCase):
    def test_checkpoint_formats_and_ema(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            weight = torch.tensor([1.0])
            ema = torch.tensor([2.0])
            torch.save({"generator": {"_fsdp_wrapped_module.model.weight": weight},
                        "generator_ema": {"model.weight": ema}}, root / "model.pt")
            torch.testing.assert_close(load_generator_state(root / "model.pt")["model.weight"], weight)
            torch.testing.assert_close(load_generator_state(root / "model.pt", use_ema=True)["model.weight"], ema)
            save_file({"weight": weight}, root / "wan.safetensors")
            for path in (root / "wan.safetensors", root):
                torch.testing.assert_close(load_generator_state(path)["model.weight"], weight)
            with self.assertRaisesRegex(ValueError, "generator_ema"):
                load_generator_state(root / "wan.safetensors", use_ema=True, require_ema=True)
            torch.save({"weight": weight}, root / "raw.pt")
            torch.testing.assert_close(load_generator_state(root / "raw.pt")["model.weight"], weight)

    def test_global_batch_size(self):
        config = SimpleNamespace(batch_size=2, total_batch_size=64)
        self.assertEqual(gradient_accumulation_steps(config, 8), 4)
        self.assertEqual(gradient_accumulation_steps(config, 32), 1)
        for total in (0, 7, 65):
            config.total_batch_size = total
            with self.assertRaises(ValueError):
                gradient_accumulation_steps(config, 8)
        config.total_batch_size = 64
        config.cpu_offload_all = True
        with self.assertRaisesRegex(ValueError, "CPU offload"):
            gradient_accumulation_steps(config, 8)
        self.assertEqual(gradient_accumulation_steps(config, 32), 1)

    def test_loader_advances_distributed_sampler_epoch(self):
        dataset = torch.utils.data.TensorDataset(torch.arange(12))
        sampler = torch.utils.data.DistributedSampler(dataset, num_replicas=1, rank=0)
        loader = torch.utils.data.DataLoader(dataset, sampler=sampler, batch_size=12)
        stream = cycle(loader)
        first, second = next(stream)[0], next(stream)[0]
        self.assertEqual(sampler.epoch, 1)
        self.assertFalse(torch.equal(first, second))
        torch.testing.assert_close(first.sort().values, second.sort().values)

    def test_empty_loader_fails_instead_of_hanging(self):
        loader = torch.utils.data.DataLoader([], batch_size=1)
        with self.assertRaisesRegex(ValueError, "empty"):
            next(cycle(loader))


if __name__ == "__main__":
    unittest.main()

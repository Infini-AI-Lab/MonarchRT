"""Weight-free FSDP check: torchrun --standalone --nproc_per_node=2 tests/smoke_fsdp.py."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.distributed as dist
from torch.distributed.checkpoint.state_dict import get_model_state_dict, StateDictOptions
from torch.distributed.device_mesh import init_device_mesh

from utils.distributed import EMA_FSDP, fsdp_wrap, launch_distributed_job


def main():
    launch_distributed_job()
    try:
        local_world_size = int(os.environ["LOCAL_WORLD_SIZE"])
        mesh = init_device_mesh("cuda", (dist.get_world_size() // local_world_size, local_world_size),
                                mesh_dim_names=("replicate", "shard"))
        for strategy in ("hybrid_full", "full"):
            torch.manual_seed(123 + dist.get_rank())
            model = fsdp_wrap(torch.nn.Linear(4,4), sharding_strategy=strategy, device_mesh=mesh)
            ema = EMA_FSDP(fsdp_wrap(torch.nn.Linear(4,4), sharding_strategy=strategy, device_mesh=mesh), decay=0.9)
            state = {"weight":torch.ones(4,4), "bias":torch.zeros(4)}
            model.load_state_dict(state)
            ema.copy_(model)
            optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
            for _ in range(2):
                (model(torch.ones(1,4,device="cuda")).mean() / 2).backward()
            optimizer.step()
            ema.update(model)
            actual = get_model_state_dict(ema.ema_model, options=StateDictOptions(full_state_dict=True))
            torch.testing.assert_close(actual["weight"], torch.full_like(actual["weight"], 0.9975))
            torch.testing.assert_close(actual["bias"], torch.full_like(actual["bias"], -0.0025))
            if dist.get_rank() == 0:
                print(f"PASS {strategy}: checkpoint load, accumulated update, and EMA", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

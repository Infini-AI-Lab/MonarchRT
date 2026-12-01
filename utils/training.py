"""Small training utilities without model or CUDA initialization."""

def gradient_accumulation_steps(config, world_size):
    per_step = config.batch_size * world_size
    total = getattr(config, "total_batch_size", per_step)
    if per_step <= 0 or total <= 0 or total % per_step:
        raise ValueError("total_batch_size must be a positive multiple of batch_size * world_size")
    steps = total // per_step
    # FSDP replaces (rather than adds to) reduced gradients when CPU offload is
    # enabled. Supporting that combination requires a different no_sync policy.
    if steps > 1 and getattr(config, "cpu_offload_all", False):
        raise ValueError("Gradient accumulation requires cpu_offload_all=false; "
                         "with CPU offload, set total_batch_size=batch_size*world_size")
    return steps

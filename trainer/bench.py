"""Training throughput for a preset on this machine's GPUs, with random tokens (no data needed).

    python bench.py base --micro-batch 32
    torchrun --nproc_per_node=4 bench.py base --micro-batch 32
"""

from __future__ import annotations

import argparse
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from model import Scratch, count_parameters, make_config
from train import autocast, env_int, make_optimizers


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("preset")
    parser.add_argument("--micro-batch", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--no-compile", action="store_true")
    args = parser.parse_args()

    rank, world, local = env_int("RANK", 0), env_int("WORLD_SIZE", 1), env_int("LOCAL_RANK", 0)
    if world > 1:
        dist.init_process_group("nccl")
    device = f"cuda:{local}"
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    config = make_config(args.preset)
    model = Scratch(config).to(device)
    optimizers = make_optimizers(model, {"lr": 1e-3, "weightDecay": 0.1})
    trained = model if args.no_compile else torch.compile(model)
    if world > 1:
        trained = DistributedDataParallel(trained, device_ids=[local])
    rows = torch.randint(6, config["vocabSize"], (args.micro_batch, args.seq_len + 1), device=device)
    started = 0.0
    for step in range(args.steps):
        if step == 10:
            torch.cuda.synchronize()
            started = time.time()
        with autocast(device):
            loss = trained(rows[:, :-1], rows[:, 1:])
        loss.backward()
        for optimizer in optimizers:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    elapsed = time.time() - started
    tokens = (args.steps - 10) * args.micro_batch * args.seq_len * world
    if rank == 0:
        print(
            f"{args.preset} {count_parameters(model) / 1e6:.1f}M, {world} x {torch.cuda.get_device_name()}: "
            f"{tokens / elapsed:,.0f} tok/s, peak memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB",
            flush=True,
        )
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

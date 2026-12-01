"""Seeding, distributed setup, samplers, and tensor gathering."""

import random

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler


def set_seed(seed: int) -> None:
    """Set Python, NumPy, and Torch seeds for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def initialize_distributed(
    rank: int,
    world_size: int,
    local_rank: int,
    init_method: str | None = None,
    backend: str | None = None,
) -> torch.device:
    """Initialize the process group and return the local device."""
    if backend is None:
        backend = "nccl" if torch.cuda.is_available() else "gloo"

    if init_method is None:
        dist.init_process_group(
            backend=backend,
            world_size=world_size,
            rank=rank,
        )
    else:
        dist.init_process_group(
            backend=backend,
            init_method=init_method,
            world_size=world_size,
            rank=rank,
        )

    if backend == "nccl":
        torch.cuda.set_device(local_rank)
        return torch.device("cuda", local_rank)
    return torch.device("cpu")


def wrap_distributed(
    model: torch.nn.Module,
    local_rank: int,
    device: torch.device,
) -> DDP:
    """Wrap a model for distributed training on the selected device."""
    if device.type == "cuda":
        return DDP(model, device_ids=[local_rank], output_device=local_rank)
    return DDP(model)


def build_dataloaders(
    train_dataset,
    test_dataset,
    batch_size: int,
    world_size: int,
    rank: int,
    num_workers: int = 4,
    pin_memory: bool = True,
):
    """Build train and evaluation loaders, keeping the final single-process batch."""
    train_sampler = DistributedSampler(
        train_dataset,
        shuffle=True,
        num_replicas=world_size,
        rank=rank,
        drop_last=True,
    )
    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory and torch.cuda.is_available(),
        "persistent_workers": num_workers > 0,
    }
    train_loader = DataLoader(
        train_dataset,
        sampler=train_sampler,
        drop_last=world_size > 1,
        **loader_kwargs,
    )
    if test_dataset is None:
        return train_loader, None
    # Single process evaluates every row. Multiple processes drop the remainder.
    eval_drop_last = world_size > 1
    test_sampler = DistributedSampler(
        test_dataset,
        shuffle=False,
        num_replicas=world_size,
        rank=rank,
        drop_last=eval_drop_last,
    )
    test_loader = DataLoader(
        test_dataset,
        sampler=test_sampler,
        drop_last=False,
        **loader_kwargs,
    )
    return train_loader, test_loader


def gather_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """Gather tensors across ranks, including uneven final batches."""
    if not dist.is_available() or not dist.is_initialized():
        return tensor

    world_size = dist.get_world_size()
    local_size = torch.tensor([tensor.shape[0]], device=tensor.device)
    sizes = [torch.zeros_like(local_size) for _ in range(world_size)]
    dist.all_gather(sizes, local_size)
    max_size = max(int(size.item()) for size in sizes)

    if tensor.shape[0] < max_size:
        padding = tensor.new_zeros((max_size - tensor.shape[0],) + tensor.shape[1:])
        tensor = torch.cat([tensor, padding], dim=0)

    gathered = [torch.zeros_like(tensor) for _ in range(world_size)]
    dist.all_gather(gathered, tensor)
    return torch.cat(
        [
            rank_tensor[: int(size.item())]
            for rank_tensor, size in zip(gathered, sizes, strict=True)
        ],
        dim=0,
    )


def cleanup_distributed() -> None:
    """Destroy the process group when it is initialized."""
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def rank_zero_print(message: str) -> None:
    """Print only from rank zero or when distributed is not initialized."""
    if not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0:
        print(message, flush=True)

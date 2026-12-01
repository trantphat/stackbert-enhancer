"""Training and evaluation loops with L2 regularization."""

import torch
from torch.utils.data import DataLoader


def l2_regularization(model: torch.nn.Module, mode: str = "squared") -> torch.Tensor:
    """Return the L2 penalty over trainable parameters."""
    if mode not in {"squared", "norm"}:
        raise ValueError(f"Unsupported L2 mode: {mode}")
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters:
        return torch.tensor(0.0)
    if mode == "squared":
        total = None
        for parameter in parameters:
            value = parameter.pow(2).sum()
            total = value if total is None else total + value
        return total
    if hasattr(torch, "_foreach_norm"):
        norms = [value.float() for value in torch._foreach_norm(parameters, 2.0)]
        return torch.stack(norms).sum()
    total = None
    for parameter in parameters:
        value = torch.norm(parameter, p=2)
        total = value if total is None else total + value
    return total


def _move_batch(batch: dict, device: torch.device) -> dict:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def train_one_epoch(
    dataloader: DataLoader,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    l2_lambda: float = 0.0,
    max_grad_norm: float = 2.0,
    max_batches: int | None = None,
    autocast_dtype: torch.dtype | None = None,
    scaler: torch.amp.GradScaler | None = None,
    l2_mode: str = "squared",
    gradient_accumulation: int = 1,
):
    """Run one training epoch and return the data loss, labels, and probabilities.

    The returned loss is a row-weighted mean and excludes the L2 penalty.
    """
    if gradient_accumulation < 1:
        raise ValueError(
            f"gradient_accumulation must be at least 1, got {gradient_accumulation}"
        )
    model.train()
    total_loss = 0.0
    total_rows = 0
    labels_batches = []
    probability_batches = []

    total_batches = len(dataloader)
    if total_batches == 0:
        raise ValueError("Cannot train on an empty dataloader.")
    if max_batches is not None:
        if max_batches < 1:
            raise ValueError(f"max_batches must be at least 1, got {max_batches}")
        total_batches = min(total_batches, max_batches)

    for batch_index, batch in enumerate(dataloader):
        if batch_index >= total_batches:
            break
        window_start = (batch_index // gradient_accumulation) * gradient_accumulation
        window_size = min(gradient_accumulation, total_batches - window_start)
        should_step = (
            (batch_index + 1) % gradient_accumulation == 0
            or batch_index + 1 == total_batches
        )
        batch = _move_batch(batch, device)
        if batch_index % gradient_accumulation == 0:
            optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=device.type,
            dtype=autocast_dtype,
            enabled=autocast_dtype is not None,
        ):
            output = model(**batch)
            data_loss = output.loss
            loss = data_loss
            if l2_lambda:
                loss = loss + l2_lambda * l2_regularization(model, l2_mode).float()

        scaled_loss = loss / window_size
        if scaler is not None:
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

        if should_step:
            if scaler is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()

        batch_rows = int(batch["labels"].shape[0])
        total_loss += float(data_loss.detach().item()) * batch_rows
        total_rows += batch_rows
        labels_batches.append(batch["labels"].detach().float())
        probability_batches.append(torch.sigmoid(output.logits).detach().float())

    return (
        total_loss / total_rows,
        torch.cat(labels_batches, dim=0),
        torch.cat(probability_batches, dim=0),
    )


@torch.inference_mode()
def evaluate(
    dataloader: DataLoader,
    model: torch.nn.Module,
    device: torch.device,
    max_batches: int | None = None,
    autocast_dtype: torch.dtype | None = None,
):
    """Evaluate a model and return the data loss, labels, and probabilities."""
    model.eval()
    total_loss = 0.0
    total_rows = 0
    labels_batches = []
    probability_batches = []

    if len(dataloader) == 0:
        raise ValueError("Cannot evaluate an empty dataloader.")
    if max_batches is not None and max_batches < 1:
        raise ValueError(f"max_batches must be at least 1, got {max_batches}")

    for batch_index, batch in enumerate(dataloader):
        if max_batches is not None and batch_index >= max_batches:
            break
        batch = _move_batch(batch, device)
        with torch.autocast(
            device_type=device.type,
            dtype=autocast_dtype,
            enabled=autocast_dtype is not None,
        ):
            output = model(**batch)
            batch_rows = int(batch["labels"].shape[0])
            total_loss += float(output.loss.detach().item()) * batch_rows
            total_rows += batch_rows
        labels_batches.append(batch["labels"].detach().float())
        probability_batches.append(torch.sigmoid(output.logits).detach().float())

    return (
        total_loss / total_rows,
        torch.cat(labels_batches, dim=0),
        torch.cat(probability_batches, dim=0),
    )

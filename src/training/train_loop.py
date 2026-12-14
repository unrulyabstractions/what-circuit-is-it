# loop.py
"""Training functions for neural network models (optimized in-memory batching)."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim

from src.math import calculate_loss, calculate_match_rate, logits_to_binary
from src.training_analysis.types import StepRecord, TrainingRecord

# Convert nats (natural log) to bits (log base 2)
NATS_TO_BITS = 1.0 / math.log(2)


def train_mlp(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    batch_size: int,
    learning_rate: float,
    epochs: int,
    loss_target: float = 0.02,
    val_frequency: int = 1,
    early_stopping_steps: int = 10,
    logger=None,
    record_training: bool = True,
    l1_lambda: float = -1.0,
) -> TrainingRecord:
    """Train an MLP model using fast in-memory tensor batching.

    Eliminates DataLoader per-batch Python overhead and reuses the forward pass
    logits (detached) for pre-update epiplexity loss recording (exact for MLPs
    without dropout or batch normalization).
    """
    device = model.device

    # Keep datasets contiguous on the target device once
    x_dev = x.to(device).contiguous()
    y_dev = y.to(device).contiguous()
    x_val_dev = x_val.to(device).contiguous()
    y_val_dev = y_val.to(device).contiguous()
    n_samples = int(x_dev.shape[0])

    # Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)

    best_loss = float("inf")
    bad_epochs = 0
    avg_loss = 0.0

    step_records: list[StepRecord] = []
    global_step = 0

    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n_samples, device=device)
        epoch_loss_sum = 0.0
        n_batches = 0

        for start in range(0, n_samples, batch_size):
            batch_idx = perm[start : start + batch_size]
            inputs = x_dev[batch_idx]
            targets = y_dev[batch_idx]

            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)

            # Reuse pre-update logits for epiplexity (identical to extra eval forward on MLP)
            if record_training:
                with torch.no_grad():
                    loss_pre_nats = F.binary_cross_entropy_with_logits(
                        logits.detach(), targets, reduction="sum"
                    )
                    loss_pre_bits = float(loss_pre_nats.item()) * NATS_TO_BITS
                step_records.append(
                    StepRecord(
                        step=global_step,
                        batch_indices=batch_idx.cpu().numpy(),
                        loss_pre_bits=loss_pre_bits,
                    )
                )

            loss = calculate_loss(model, logits, targets, l1_lambda=l1_lambda)
            loss.backward()
            optimizer.step()

            epoch_loss_sum += float(loss.item())
            n_batches += 1
            global_step += 1

        avg_loss = epoch_loss_sum / max(n_batches, 1)

        if avg_loss < best_loss - 1e-5:
            best_loss = avg_loss
            bad_epochs = 0
        else:
            bad_epochs += 1

        # Progress / validation
        if (epoch + 1) % val_frequency == 0 and logger is not None:
            model.eval()
            with torch.inference_mode():
                train_logits = model(x_dev)
                train_acc = calculate_match_rate(y_dev, logits_to_binary(train_logits)).item()

                val_logits = model(x_val_dev)
                val_loss = calculate_loss(model, val_logits, y_val_dev).item()
                val_acc = calculate_match_rate(y_val_dev, logits_to_binary(val_logits)).item()

                logger.info(
                    f"Epoch [{epoch + 1}/{epochs}], "
                    f"Train Loss: {avg_loss:.4f}, Train Accuracy: {train_acc:.4f}"
                )
                logger.info(
                    f"Val Loss: {val_loss:.4f}, Val Accuracy: {val_acc:.4f}, Bad Epochs: {bad_epochs}"
                )

        # Early stopping
        if avg_loss < loss_target or bad_epochs >= early_stopping_steps:
            break

    return TrainingRecord(
        avg_loss=avg_loss,
        batch_size=batch_size,
        step_records=step_records,
    )

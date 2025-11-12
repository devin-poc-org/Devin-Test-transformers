#!/usr/bin/env python
"""
Demonstration of manual FP16 mixed precision training using torch.cuda.amp.

This example shows how to implement FP16 training manually without using
the HuggingFace Trainer class. The Trainer implements this automatically
when fp16=True is passed to TrainingArguments.
"""

import torch
from datasets import load_dataset
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from transformers import AutoModelForSequenceClassification, AutoTokenizer


def train_with_fp16_manual(
    model_name="bert-base-uncased",
    dataset_name="glue",
    dataset_config="mrpc",
    num_epochs=1,
    batch_size=8,
    learning_rate=2e-5,
):
    """Demonstrates manual FP16 training implementation."""

    # Load model and tokenizer
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Move model to GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # Load and prepare dataset
    dataset = load_dataset(dataset_name, dataset_config)

    def tokenize_function(examples):
        return tokenizer(examples["sentence1"], examples["sentence2"], truncation=True, padding="max_length")

    tokenized_dataset = dataset["train"].map(tokenize_function, batched=True)
    tokenized_dataset = tokenized_dataset.remove_columns(["sentence1", "sentence2", "idx"])
    tokenized_dataset = tokenized_dataset.rename_column("label", "labels")
    tokenized_dataset.set_format("torch")

    dataloader = DataLoader(tokenized_dataset, batch_size=batch_size, shuffle=True)

    # Initialize optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    # Initialize GradScaler for FP16 training
    # GradScaler prevents gradient underflow by scaling the loss before backward pass
    scaler = GradScaler()

    print(f"Training with FP16 on {device}")
    print(f"Batch size: {batch_size}, Epochs: {num_epochs}")

    model.train()
    for epoch in range(num_epochs):
        for step, batch in enumerate(dataloader):
            # Move batch to device
            batch = {k: v.to(device) for k, v in batch.items()}

            # Forward pass with autocast
            # autocast automatically casts operations to fp16 where safe for speed
            with autocast():
                outputs = model(**batch)
                loss = outputs.loss

            # Backward pass with gradient scaling
            # scaler.scale() scales the loss to prevent gradient underflow
            scaler.scale(loss).backward()

            # Optimizer step with gradient unscaling
            # scaler.step() unscales gradients before optimizer.step()
            scaler.step(optimizer)

            # Update scaler for next iteration
            scaler.update()

            optimizer.zero_grad()

            if step % 10 == 0:
                print(f"Epoch {epoch}, Step {step}, Loss: {loss.item():.4f}")

            # Limit to 50 steps for demo purposes
            if step >= 50:
                break

    # Save checkpoint with scaler state
    # Including scaler state_dict ensures training can be resumed correctly
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "epoch": epoch,
    }
    torch.save(checkpoint, "/tmp/fp16_checkpoint.pt")
    print("Training complete. Checkpoint saved with scaler state to /tmp/fp16_checkpoint.pt")

    # Demonstrate loading checkpoint
    print("\nDemonstrating checkpoint loading...")
    loaded_checkpoint = torch.load("/tmp/fp16_checkpoint.pt")
    model.load_state_dict(loaded_checkpoint["model_state_dict"])
    optimizer.load_state_dict(loaded_checkpoint["optimizer_state_dict"])
    scaler.load_state_dict(loaded_checkpoint["scaler_state_dict"])
    print(f"Successfully loaded checkpoint from epoch {loaded_checkpoint['epoch']}")


if __name__ == "__main__":
    import sys

    print("=" * 60)
    print("FP16 Mixed Precision Training Demo")
    print("=" * 60)
    print("\nThis script demonstrates manual FP16 training implementation")
    print("using torch.cuda.amp.autocast() and GradScaler().\n")
    print("The HuggingFace Trainer class implements this automatically")
    print("when fp16=True is passed to TrainingArguments.\n")
    print("Key FP16 components demonstrated:")
    print("  1. autocast() - Automatic mixed precision")
    print("  2. GradScaler() - Gradient scaling to prevent underflow")
    print("  3. Checkpoint saving with scaler state")
    print("=" * 60)
    print()

    if not torch.cuda.is_available():
        print("WARNING: CUDA not available. Running on CPU (FP16 requires GPU).")
        print("The demo will run but won't use actual FP16 precision.\n")

    try:
        train_with_fp16_manual()
    except KeyboardInterrupt:
        print("\nTraining interrupted by user.")
        sys.exit(0)
    except Exception as e:
        print(f"\nError during training: {e}")
        print("Make sure you have the required dependencies installed:")
        print("  pip install transformers datasets torch")
        sys.exit(1)

"""
Demo training script for W&B sweeps with MNIST.
Simulates realistic training metrics and logs tables with images.
"""

import math
import random
import wandb
import numpy as np
from tqdm import tqdm


def download_mnist():
    """Download MNIST using keras (lightweight, no torch needed)."""
    try:
        from tensorflow.keras.datasets import mnist
        (x_train, y_train), (x_test, y_test) = mnist.load_data()
    except ImportError:
        # Fallback: generate synthetic MNIST-like data
        print("TensorFlow not found, generating synthetic data...")
        x_train = np.random.randint(0, 256, (60000, 28, 28), dtype=np.uint8)
        y_train = np.random.randint(0, 10, 60000)
        x_test = np.random.randint(0, 256, (10000, 28, 28), dtype=np.uint8)
        y_test = np.random.randint(0, 10, 10000)

    return (x_train, y_train), (x_test, y_test)


def simulate_training_curve(epoch, total_epochs, config, noise_scale=0.02):
    """
    Generate realistic-looking training metrics based on hyperparameters.
    Better hyperparams = better final metrics + faster convergence.
    """
    # Hyperparameter quality score (0-1, higher is better)
    lr_quality = 1 - abs(math.log10(config.learning_rate) + 3) / 2  # optimal around 1e-3
    lr_quality = max(0, min(1, lr_quality))

    batch_quality = 1 - abs(math.log2(config.batch_size) - 5) / 3  # optimal around 32
    batch_quality = max(0, min(1, batch_quality))

    hidden_quality = min(config.hidden_size / 256, 1.0)  # bigger is better up to 256

    dropout_quality = 1 - abs(config.dropout - 0.3) / 0.3  # optimal around 0.3
    dropout_quality = max(0, min(1, dropout_quality))

    # Overall quality determines final achievable accuracy
    quality = (lr_quality * 0.4 + batch_quality * 0.2 +
               hidden_quality * 0.25 + dropout_quality * 0.15)

    # Convergence speed affected by learning rate
    convergence_speed = 1 + (lr_quality - 0.5) * 0.5

    # Progress through training (0 to 1)
    progress = (epoch + 1) / total_epochs

    # Exponential decay for loss, sigmoid growth for accuracy
    base_loss = 2.3  # log(10) for random guessing
    final_loss = 0.05 + (1 - quality) * 0.5  # best case ~0.05, worst ~0.55

    # Smooth curve with some variance
    decay = 1 - math.exp(-3 * progress * convergence_speed)
    train_loss = base_loss - (base_loss - final_loss) * decay
    train_loss += random.gauss(0, noise_scale * (1 - progress))  # less noise as training progresses
    train_loss = max(final_loss * 0.9, train_loss)

    # Validation loss slightly higher with occasional spikes
    val_loss = train_loss * (1.05 + random.gauss(0, 0.03))
    if random.random() < 0.1:  # occasional spike
        val_loss *= 1.1

    # Accuracy curves (inverse of loss, roughly)
    max_acc = 0.85 + quality * 0.14  # 85% to 99% based on quality
    train_acc = max_acc * decay + random.gauss(0, noise_scale * 0.5)
    train_acc = min(max_acc, max(0.1, train_acc))

    val_acc = train_acc * (0.98 + random.gauss(0, 0.01))  # slightly lower
    val_acc = min(0.99, max(0.1, val_acc))

    return {
        "train/loss": train_loss,
        "train/accuracy": train_acc,
        "val/loss": val_loss,
        "val/accuracy": val_acc,
        "epoch": epoch,
    }


def create_predictions_table(images, labels, config, quality_score):
    """Create a wandb.Table with sample predictions."""
    n_samples = min(20, len(images))
    indices = random.sample(range(len(images)), n_samples)

    columns = ["image", "true_label", "predicted_label", "confidence", "correct"]
    data = []

    for idx in indices:
        img = images[idx]
        true_label = int(labels[idx])

        # Simulate prediction based on quality
        if random.random() < quality_score:
            pred_label = true_label
            confidence = random.uniform(0.7, 0.99)
        else:
            # Wrong prediction
            pred_label = random.choice([i for i in range(10) if i != true_label])
            confidence = random.uniform(0.3, 0.7)

        data.append([
            wandb.Image(img),
            true_label,
            pred_label,
            round(confidence, 3),
            pred_label == true_label
        ])

    return wandb.Table(columns=columns, data=data)


def train():
    """Main training function."""
    # Initialize wandb run
    run = wandb.init()
    config = wandb.config

    # Download/load MNIST
    (x_train, y_train), (x_test, y_test) = download_mnist()

    # Calculate quality score for this config
    lr_quality = 1 - abs(math.log10(config.learning_rate) + 3) / 2
    lr_quality = max(0, min(1, lr_quality))
    batch_quality = 1 - abs(math.log2(config.batch_size) - 5) / 3
    batch_quality = max(0, min(1, batch_quality))
    hidden_quality = min(config.hidden_size / 256, 1.0)
    dropout_quality = 1 - abs(config.dropout - 0.3) / 0.3
    dropout_quality = max(0, min(1, dropout_quality))
    quality_score = 0.5 + (lr_quality * 0.4 + batch_quality * 0.2 +
                           hidden_quality * 0.25 + dropout_quality * 0.15) * 0.4

    # Log some sample training images at start
    sample_indices = random.sample(range(len(x_train)), 16)
    wandb.log({
        "samples/training_images": [
            wandb.Image(x_train[i], caption=f"Label: {y_train[i]}")
            for i in sample_indices
        ]
    })

    # Simulate training epochs
    epochs = config.epochs
    best_val_acc = 0

    for epoch in tqdm(range(epochs), desc="Training"):
        # Get metrics for this epoch
        metrics = simulate_training_curve(epoch, epochs, config)

        # Track best validation accuracy
        if metrics["val/accuracy"] > best_val_acc:
            best_val_acc = metrics["val/accuracy"]

        # Add learning rate to metrics
        metrics["learning_rate"] = config.learning_rate

        # Log metrics
        wandb.log(metrics)

        # Small delay to simulate actual training (comment out for faster runs)
        # time.sleep(0.1)

    # Log final predictions table
    predictions_table = create_predictions_table(x_test, y_test, config, quality_score)
    wandb.log({"predictions": predictions_table})


    # Log summary metrics
    wandb.summary["best_val_accuracy"] = best_val_acc
    wandb.summary["quality_score"] = quality_score

    wandb.finish()


if __name__ == "__main__":
    train()

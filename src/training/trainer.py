"""
Training loop for MolDockNet with:
  - early stopping
  - cosine LR annealing
  - per-epoch logging
  - model checkpointing
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch_geometric.loader import DataLoader as GeoDataLoader
from torch.utils.data import DataLoader
from tqdm import tqdm
from typing import Optional

from .metrics import compute_metrics


def _collate(batch):
    """Custom collate: separates graphs and fingerprints."""
    from torch_geometric.data import Batch
    graphs, fps = zip(*batch)
    return Batch.from_data_list(graphs), torch.stack(fps)


class Trainer:
    """
    Manages the full training lifecycle for MolDockNet.

    Usage:
        trainer = Trainer(model, config)
        history = trainer.fit(train_dataset, val_dataset)
        metrics = trainer.evaluate(test_dataset)
    """

    def __init__(self, model, config: dict, device: str = None):
        self.model = model
        self.config = config
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        lr = config["training"]["learning_rate"]
        wd = config["training"]["weight_decay"]
        self.optimizer = Adam(model.parameters(), lr=lr, weight_decay=wd)
        self.criterion = nn.MSELoss()
        self.history = {"train_loss": [], "val_loss": [], "val_metrics": []}

    def _make_loader(self, dataset, shuffle: bool = True):
        return DataLoader(
            dataset,
            batch_size=self.config["training"]["batch_size"],
            shuffle=shuffle,
            collate_fn=_collate,
            num_workers=0,
        )

    def _run_epoch(self, loader, training: bool = True):
        self.model.train(training)
        total_loss = 0.0
        all_preds, all_labels = [], []

        ctx = torch.enable_grad() if training else torch.no_grad()
        with ctx:
            for graphs, fps in loader:
                graphs = graphs.to(self.device)
                fps    = fps.to(self.device)
                labels = graphs.y.to(self.device)

                preds = self.model(graphs, fps)
                loss  = self.criterion(preds, labels)

                if training:
                    self.optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    self.optimizer.step()

                total_loss += loss.item() * len(labels)
                all_preds.append(preds.detach().cpu().numpy())
                all_labels.append(labels.detach().cpu().numpy())

        avg_loss = total_loss / len(loader.dataset)
        all_preds  = np.concatenate(all_preds)
        all_labels = np.concatenate(all_labels)
        return avg_loss, all_preds, all_labels

    def fit(self, train_dataset, val_dataset) -> dict:
        epochs  = self.config["training"]["epochs"]
        patience = self.config["training"]["patience"]
        save_dir = self.config["logging"]["save_dir"]
        os.makedirs(save_dir, exist_ok=True)

        scheduler = CosineAnnealingLR(self.optimizer, T_max=epochs)

        train_loader = self._make_loader(train_dataset, shuffle=True)
        val_loader   = self._make_loader(val_dataset,   shuffle=False)

        best_val_loss = float("inf")
        no_improve    = 0

        print(f"\nTraining on {self.device}  |  {self.model.count_parameters():,} parameters\n")
        print(f"{'Epoch':>6} {'Train Loss':>12} {'Val Loss':>10} {'R²':>8} {'RMSE':>8}")
        print("─" * 52)

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            train_loss, _, _ = self._run_epoch(train_loader, training=True)
            val_loss, val_preds, val_labels = self._run_epoch(val_loader, training=False)

            metrics = compute_metrics(val_labels, val_preds)
            scheduler.step()

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["val_metrics"].append(metrics)

            log_every = self.config["logging"].get("log_every", 10)
            if epoch % log_every == 0 or epoch == 1:
                elapsed = time.time() - t0
                print(f"{epoch:>6} {train_loss:>12.4f} {val_loss:>10.4f} "
                      f"{metrics['r2']:>8.4f} {metrics['rmse']:>8.4f}  [{elapsed:.1f}s]")

            # Early stopping & checkpointing
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                no_improve = 0
                ckpt_path = os.path.join(save_dir, "best_model.pt")
                torch.save(self.model.state_dict(), ckpt_path)
            else:
                no_improve += 1
                if no_improve >= patience:
                    print(f"\nEarly stopping at epoch {epoch} (no improvement for {patience} epochs)")
                    break

        print("\n✓ Training complete. Best val loss:", round(best_val_loss, 4))
        return self.history

    def evaluate(self, test_dataset) -> dict:
        """Run inference on a test dataset and return metrics."""
        loader = self._make_loader(test_dataset, shuffle=False)
        _, preds, labels = self._run_epoch(loader, training=False)
        metrics = compute_metrics(labels, preds)
        print("\nTest set metrics:")
        for k, v in metrics.items():
            print(f"  {k:>12}: {v}")
        return metrics, preds, labels

    def load_best(self, save_dir: Optional[str] = None):
        """Load the best checkpoint saved during training."""
        save_dir = save_dir or self.config["logging"]["save_dir"]
        ckpt = os.path.join(save_dir, "best_model.pt")
        self.model.load_state_dict(torch.load(ckpt, map_location=self.device))
        print(f"Loaded best model from {ckpt}")

import copy

import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import asdict, dataclass
import json

from .policy import PolicyNetwork, PolicyOptimizer
from .safety import SafetyValidator


@dataclass
class TrainingConfig:
    """Settings for ``Trainer`` (behavior cloning) and ``policy_optimizer`` (PPO).

    ``use_data_augmentation`` adds Gaussian noise to each training batch's
    observations: ``augmentation_noise`` times that feature's spread in the
    batch. ``use_safety_constraints`` limits the demonstrated actions with the
    ``SafetyValidator`` given to ``Trainer``; without one there is nothing to
    apply. The entropy and value coefficients only affect ``policy_optimizer``.
    """

    obs_dim: int
    action_dim: int
    batch_size: int = 32
    num_epochs: int = 100
    learning_rate: float = 0.001
    hidden_sizes: List[int] = None
    use_data_augmentation: bool = True
    use_safety_constraints: bool = True
    entropy_coefficient: float = 0.01
    value_loss_coefficient: float = 0.5
    max_gradient_norm: float = 0.5
    checkpoint_interval: int = 10  # epochs between progress lines and saved copies of the model
    augmentation_noise: float = 0.01

    def __post_init__(self):
        if self.hidden_sizes is None:
            self.hidden_sizes = [256, 256]

    def to_dict(self) -> Dict:
        return asdict(self)

    def policy_optimizer(self, policy: PolicyNetwork) -> PolicyOptimizer:
        """A ``PolicyOptimizer`` with this config's learning rate, coefficients and clipping."""
        return PolicyOptimizer(
            policy,
            learning_rate=self.learning_rate,
            entropy_coef=self.entropy_coefficient,
            value_loss_coef=self.value_loss_coefficient,
            max_grad_norm=self.max_gradient_norm,
        )

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "TrainingConfig":
        with open(path, "r") as f:
            data = json.load(f)
        return cls(**data)


class Trainer:
    def __init__(self, config: TrainingConfig, safety_validator: Optional[SafetyValidator] = None):
        self.config = config
        self.safety_validator = safety_validator
        self.training_log = []
        self.validation_log = []
        self.best_loss = float("inf")
        self.best_epoch = 0
        self.checkpoints: Dict[int, object] = {}

    def train_epoch(
        self,
        model,
        train_observations: np.ndarray,
        train_actions: np.ndarray,
        epoch: int,
    ) -> Dict:
        """One pass over all samples, in order; the last batch may be smaller."""
        num_samples = len(train_observations)
        if num_samples == 0:
            raise ValueError("no training samples")

        corrected = 0
        epoch_loss = 0.0
        epoch_mse = 0.0

        for start_idx in range(0, num_samples, self.config.batch_size):
            end_idx = start_idx + self.config.batch_size

            batch_obs = train_observations[start_idx:end_idx]
            batch_actions = train_actions[start_idx:end_idx]

            if self.config.use_safety_constraints and self.safety_validator is not None:
                limited = np.array([self.safety_validator.limit_action(a) for a in batch_actions])
                corrected += int(np.sum(np.any(limited != batch_actions, axis=1)))
                batch_actions = limited

            if self.config.use_data_augmentation:
                scale = self.config.augmentation_noise * np.std(batch_obs, axis=0)
                batch_obs = batch_obs + np.random.randn(*batch_obs.shape) * scale

            loss_obj = model.train_step(
                batch_obs, batch_actions, max_grad_norm=self.config.max_gradient_norm
            )

            epoch_loss += loss_obj.total_loss * len(batch_obs)
            epoch_mse += loss_obj.mse_loss * len(batch_obs)

        avg_loss = epoch_loss / num_samples
        avg_mse = epoch_mse / num_samples

        log_entry = {
            "epoch": epoch,
            "train_loss": avg_loss,
            "train_mse": avg_mse,
            "learning_rate": loss_obj.learning_rate,
            "actions_corrected": corrected,
        }

        self.training_log.append(log_entry)

        return log_entry

    def validate(
        self,
        model,
        val_observations: np.ndarray,
        val_actions: np.ndarray,
        epoch: int,
    ) -> Dict:
        mse_loss, kl_div = model.evaluate(val_observations, val_actions)

        total_loss = mse_loss

        log_entry = {
            "epoch": epoch,
            "val_loss": total_loss,
            "val_mse": mse_loss,
            "val_kl": kl_div,
        }

        self.validation_log.append(log_entry)

        if total_loss < self.best_loss:
            self.best_loss = total_loss
            self.best_epoch = epoch

        return log_entry

    def train(
        self,
        model,
        train_observations: np.ndarray,
        train_actions: np.ndarray,
        val_observations: Optional[np.ndarray] = None,
        val_actions: Optional[np.ndarray] = None,
        early_stopping_patience: int = 10,
    ) -> Dict:
        """Train for ``num_epochs``, stopping early if validation stops improving.

        ``best_loss``/``best_epoch`` are the best validation loss, or the best
        training loss when there is no validation data. Copies of the model at
        every ``checkpoint_interval`` are kept in ``self.checkpoints``.
        """
        epochs_trained = 0
        patience_counter = 0
        best_val_loss = float("inf")

        for epoch in range(self.config.num_epochs):
            train_log = self.train_epoch(model, train_observations, train_actions, epoch)
            epochs_trained = epoch + 1

            if val_observations is not None and val_actions is not None:
                val_log = self.validate(model, val_observations, val_actions, epoch)

                if val_log["val_loss"] < best_val_loss:
                    best_val_loss = val_log["val_loss"]
                    patience_counter = 0
                else:
                    patience_counter += 1

                if patience_counter >= early_stopping_patience:
                    print(f"Early stopping at epoch {epoch}")
                    break

            elif train_log["train_loss"] < self.best_loss:
                self.best_loss = train_log["train_loss"]
                self.best_epoch = epoch

            if (epoch + 1) % self.config.checkpoint_interval == 0:
                self.checkpoints[epoch] = copy.deepcopy(model)
                print(f"Epoch {epoch + 1}: {train_log}")

        return {
            "num_epochs_trained": epochs_trained,
            "best_loss": self.best_loss,
            "best_epoch": self.best_epoch,
            "training_history": self.training_log,
            "validation_history": self.validation_log,
        }

    def get_training_summary(self) -> Dict:
        if not self.training_log:
            return {}

        train_losses = np.array([h["train_loss"] for h in self.training_log])
        train_mses = np.array([h["train_mse"] for h in self.training_log])

        summary = {
            "total_epochs": len(self.training_log),
            "best_epoch": self.best_epoch,
            "best_loss": float(self.best_loss),
            "final_loss": float(self.training_log[-1]["train_loss"]),
            "avg_loss": float(np.mean(train_losses)),
            "min_loss": float(np.min(train_losses)),
            "max_loss": float(np.max(train_losses)),
            "avg_mse": float(np.mean(train_mses)),
            "loss_improvement": float(train_losses[0] - train_losses[-1]),
        }

        if self.validation_log:
            val_losses = np.array([h["val_loss"] for h in self.validation_log])
            summary["val_best_loss"] = float(np.min(val_losses))
            summary["val_final_loss"] = float(self.validation_log[-1]["val_loss"])

        return summary

    def plot_training_curve(self) -> Dict:
        if not self.training_log:
            return {}

        epochs = np.array([h["epoch"] for h in self.training_log])
        train_losses = np.array([h["train_loss"] for h in self.training_log])

        curve_data = {
            "epochs": epochs.tolist(),
            "train_losses": train_losses.tolist(),
        }

        if self.validation_log:
            val_epochs = np.array([h["epoch"] for h in self.validation_log])
            val_losses = np.array([h["val_loss"] for h in self.validation_log])

            curve_data["val_epochs"] = val_epochs.tolist()
            curve_data["val_losses"] = val_losses.tolist()

        return curve_data

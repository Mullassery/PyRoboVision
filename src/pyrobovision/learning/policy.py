import numpy as np
from typing import Tuple, List, Dict, Optional
from dataclasses import dataclass


@dataclass
class PolicyState:
    observations: np.ndarray
    actions: np.ndarray
    log_probs: np.ndarray
    values: np.ndarray
    rewards: np.ndarray
    masks: np.ndarray


class PolicyNetwork:
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_sizes: List[int] = None,
        use_value_head: bool = True,
    ):
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden_sizes = hidden_sizes or [128, 128]
        self.use_value_head = use_value_head

        self.policy_weights = []
        self.policy_biases = []

        self.value_weights = []
        self.value_biases = []

        self._initialize_networks()

        self.action_log_std = np.zeros(action_dim)
        self.action_std = np.exp(self.action_log_std)

    def _initialize_networks(self) -> None:
        layer_sizes = [self.obs_dim] + self.hidden_sizes

        for i in range(len(layer_sizes) - 1):
            # He initialization: keeps the signal and gradient scale through ReLU layers.
            w = np.random.randn(layer_sizes[i], layer_sizes[i + 1]) * np.sqrt(2.0 / layer_sizes[i])
            b = np.zeros((1, layer_sizes[i + 1]))

            self.policy_weights.append(w)
            self.policy_biases.append(b)

            if self.use_value_head:
                self.value_weights.append(w.copy())
                self.value_biases.append(b.copy())

        policy_output_w = np.random.randn(self.hidden_sizes[-1], self.action_dim) * 0.01
        policy_output_b = np.zeros((1, self.action_dim))

        self.policy_weights.append(policy_output_w)
        self.policy_biases.append(policy_output_b)

        if self.use_value_head:
            value_output_w = np.random.randn(self.hidden_sizes[-1], 1) * 0.01
            value_output_b = np.zeros((1, 1))

            self.value_weights.append(value_output_w)
            self.value_biases.append(value_output_b)

    def forward_policy(self, observations: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        x = observations

        for i in range(len(self.policy_weights) - 1):
            z = x @ self.policy_weights[i] + self.policy_biases[i]
            x = np.maximum(0, z)

        mu = x @ self.policy_weights[-1] + self.policy_biases[-1]

        return mu, self.action_std

    def forward_value(self, observations: np.ndarray) -> np.ndarray:
        if not self.use_value_head:
            return np.zeros((observations.shape[0], 1))

        x = observations

        for i in range(len(self.value_weights) - 1):
            z = x @ self.value_weights[i] + self.value_biases[i]
            x = np.maximum(0, z)

        value = x @ self.value_weights[-1] + self.value_biases[-1]

        return value

    def sample_action(self, observation: np.ndarray, deterministic: bool = False) -> Tuple[np.ndarray, float]:
        if observation.ndim == 1:
            observation = observation.reshape(1, -1)

        mu, std = self.forward_policy(observation)

        action = mu[0].copy()
        if not deterministic:
            action += np.random.randn(self.action_dim) * std

        return action, float(self.compute_log_probs(action[None], mu, std)[0])

    def compute_log_probs(self, actions: np.ndarray, mu: np.ndarray, std: np.ndarray) -> np.ndarray:
        """Log density of ``actions`` under the diagonal Gaussian policy."""
        return -0.5 * np.sum(
            np.log(2 * np.pi * std ** 2) + ((actions - mu) ** 2) / (std ** 2), axis=1
        )

    def update_std(self, new_std: np.ndarray) -> None:
        self.action_std = np.asarray(new_std, dtype=float)
        self.action_log_std = np.log(self.action_std)


class PolicyOptimizer:
    """PPO: clipped policy objective, value regression and entropy bonus, with Adam."""

    def __init__(
        self,
        policy: PolicyNetwork,
        learning_rate: float = 0.0003,
        entropy_coef: float = 0.01,
        value_loss_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        clip_ratio: float = 0.2,
    ):
        self.clip_ratio = clip_ratio
        self._adam_step = 0
        self._adam_moments: List[Tuple[np.ndarray, np.ndarray]] = []
        self.policy = policy
        self.learning_rate = learning_rate
        self.entropy_coef = entropy_coef
        self.value_loss_coef = value_loss_coef
        self.max_grad_norm = max_grad_norm

        self.update_history = []

    def compute_gae(
        self,
        rewards: np.ndarray,
        values: np.ndarray,
        gamma: float = 0.99,
        lambda_: float = 0.95,
        dones: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generalized advantage estimates and returns for consecutive steps.

        ``dones[t]`` true ends an episode at step ``t``: nothing is carried
        back over it. The last step is always treated as an episode end.
        """
        rewards, values = np.asarray(rewards, dtype=float), np.asarray(values, dtype=float)
        advantages = np.zeros_like(rewards)
        advantage = 0.0

        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1 or (dones is not None and dones[t]):
                next_value = 0.0
                advantage = 0.0
            else:
                next_value = values[t + 1]

            delta = rewards[t] + gamma * next_value - values[t]
            advantage = delta + gamma * lambda_ * advantage

            advantages[t] = advantage

        returns = advantages + values

        return advantages, returns

    @staticmethod
    def _forward(weights, biases, x):
        activations = [x]
        for w, b in zip(weights[:-1], biases[:-1]):
            activations.append(np.maximum(0, activations[-1] @ w + b))
        return activations[-1] @ weights[-1] + biases[-1], activations

    @staticmethod
    def _backward(weights, activations, delta) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        w_grads, b_grads = [], []
        for i in range(len(weights) - 1, -1, -1):
            w_grads.insert(0, activations[i].T @ delta)
            b_grads.insert(0, np.sum(delta, axis=0, keepdims=True))
            if i > 0:
                delta = (delta @ weights[i].T) * (activations[i] > 0)
        return w_grads, b_grads

    def _losses_and_gradients(self, observations, actions, old_log_probs, advantages, returns, weights):
        policy = self.policy
        std = policy.action_std
        mu, policy_acts = self._forward(policy.policy_weights, policy.policy_biases, observations)
        log_probs = policy.compute_log_probs(actions, mu, std)

        ratio = np.exp(np.clip(log_probs - old_log_probs, -20, 20))
        unclipped = ratio * advantages
        clipped = np.clip(ratio, 1 - self.clip_ratio, 1 + self.clip_ratio) * advantages
        policy_loss = -float(np.sum(weights * np.minimum(unclipped, clipped)))
        entropy = float(np.sum(np.log(std) + 0.5 * np.log(2 * np.pi * np.e)))

        # d(policy_loss)/d(log_prob); samples past the clip have no gradient.
        d_log_prob = -weights * unclipped * (unclipped <= clipped)
        error = (actions - mu) / std
        w_grads, b_grads = self._backward(
            policy.policy_weights, policy_acts, d_log_prob[:, None] * error / std
        )
        log_std_grad = np.sum(d_log_prob[:, None] * (error**2 - 1), axis=0) - self.entropy_coef
        params = policy.policy_weights + policy.policy_biases + [policy.action_log_std]
        grads = w_grads + b_grads + [log_std_grad]

        value_loss = 0.0
        if policy.use_value_head:
            predicted, value_acts = self._forward(policy.value_weights, policy.value_biases, observations)
            residual = predicted[:, 0] - returns
            value_loss = float(np.sum(weights * residual**2))
            delta = (self.value_loss_coef * 2 * weights * residual)[:, None]
            vw_grads, vb_grads = self._backward(policy.value_weights, value_acts, delta)
            params += policy.value_weights + policy.value_biases
            grads += vw_grads + vb_grads

        return policy_loss, value_loss, entropy, params, grads

    def _apply(self, params: List[np.ndarray], grads: List[np.ndarray]) -> float:
        """Clip the global gradient norm, take one Adam step in place, return the raw norm."""
        norm = float(np.sqrt(sum(np.sum(g**2) for g in grads)))
        scale = min(1.0, self.max_grad_norm / (norm + 1e-12))
        if not self._adam_moments:
            self._adam_moments = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
        self._adam_step += 1
        for param, grad, (m, v) in zip(params, grads, self._adam_moments):
            grad = grad * scale
            m *= 0.9
            m += 0.1 * grad
            v *= 0.999
            v += 0.001 * grad**2
            m_hat = m / (1 - 0.9**self._adam_step)
            v_hat = v / (1 - 0.999**self._adam_step)
            param -= self.learning_rate * m_hat / (np.sqrt(v_hat) + 1e-8)
        self.policy.action_std = np.exp(self.policy.action_log_std)
        return norm

    def update(
        self,
        observations: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        values: np.ndarray,
        masks: np.ndarray,
        num_epochs: int = 3,
        dones: Optional[np.ndarray] = None,
        old_log_probs: Optional[np.ndarray] = None,
    ) -> Dict:
        """Train the policy (and value head) on one rollout of consecutive steps.

        Args:
            masks: per-step weight, shape (N,) or (N, 1); 0 leaves a step out.
            dones: true where an episode ended.
            old_log_probs: log-probabilities when the actions were sampled;
                default: the current policy, i.e. it collected this rollout.

        Returns:
            Losses averaged over the epochs, each measured before its step.
        """
        observations = np.asarray(observations, dtype=float)
        actions = np.asarray(actions, dtype=float)
        weights = np.asarray(masks, dtype=float).reshape(len(observations), -1)[:, 0]
        if weights.sum() <= 0:
            raise ValueError("masks leave no step to train on")

        advantages, returns = self.compute_gae(rewards, np.asarray(values).flatten(), dones=dones)
        used = weights > 0
        advantages = (advantages - np.mean(advantages[used])) / (np.std(advantages[used]) + 1e-8)
        weights = weights / weights.sum()

        if old_log_probs is None:
            mu, std = self.policy.forward_policy(observations)
            old_log_probs = self.policy.compute_log_probs(actions, mu, std)

        history = []
        for _ in range(num_epochs):
            policy_loss, value_loss, entropy, params, grads = self._losses_and_gradients(
                observations, actions, np.asarray(old_log_probs), advantages, returns, weights
            )
            history.append((policy_loss, value_loss, entropy, self._apply(params, grads)))

        policy_loss, value_loss, entropy, grad_norm = (float(v) for v in np.mean(history, axis=0))
        update_info = {
            "policy_loss": policy_loss,
            "value_loss": value_loss,
            "entropy": entropy,
            "total_loss": policy_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy,
            "grad_norm": grad_norm,
            "learning_rate": self.learning_rate,
        }

        self.update_history.append(update_info)

        return update_info

    def get_statistics(self) -> Dict:
        if not self.update_history:
            return {}

        policy_losses = np.array([h["policy_loss"] for h in self.update_history])
        entropies = np.array([h["entropy"] for h in self.update_history])

        return {
            "num_updates": len(self.update_history),
            "avg_policy_loss": float(np.mean(policy_losses)),
            "avg_entropy": float(np.mean(entropies)),
            "learning_rate": self.learning_rate,
        }

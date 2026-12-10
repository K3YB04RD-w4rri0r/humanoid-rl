"""PPO that reports its gradients: norms as scalars, and histograms on W&B.

rsl_rl clips the actor and critic gradients to max_grad_norm, then drops the norm. Here, hooks
measure each network's norm after every backward pass, before the clip, and update() returns
per iteration (logged under Loss/ by rsl_rl):

- grad_norm/<net>: mean norm over the iteration's minibatches;
- grad_norm/<net>_max: largest norm;
- grad_clipped/<net>: fraction of minibatches clipped (norm above max_grad_norm). Near 1, the
  step size is set by the clip rather than by the learning rate.

With several GPUs the norms are those of this process, before the gradients are averaged
across GPUs: on rank 0, the one that logs, they are noisier than the averaged gradient.

On W&B, wandb.watch adds per-layer histograms of the gradients every histogram_interval
iterations (the "gradients/" panels).
"""

from __future__ import annotations

import torch
from rsl_rl.algorithms import PPO
from torch import nn

try:
  import wandb
except ModuleNotFoundError:
  wandb = None


class GradLoggingPPO(PPO):
  def __init__(self, *args, histogram_interval: int = 50, **kwargs):
    super().__init__(*args, **kwargs)
    self.histogram_interval = histogram_interval
    self._nets: dict[str, nn.Module] = {"actor": self._raw_actor, "critic": self._raw_critic}
    self._sq_sum = {name: torch.zeros((), device=self.device) for name in self._nets}
    self._norms: dict[str, list[torch.Tensor]] = {name: [] for name in self._nets}
    for name, net in self._nets.items():
      for param in net.parameters():
        if param.requires_grad:
          param.register_post_accumulate_grad_hook(self._accumulate(name))
    # Runs after rsl_rl's clip, before the step: the hooks above already saw the unclipped grads.
    self.optimizer.register_step_pre_hook(lambda *_: self._close_minibatch())
    self._watching = False

  def _accumulate(self, name: str):
    def hook(param: torch.Tensor) -> None:
      assert param.grad is not None  # Called once the gradient is accumulated.
      self._sq_sum[name] += param.grad.detach().pow(2).sum()

    return hook

  def _close_minibatch(self) -> None:
    for name in self._nets:
      self._norms[name].append(self._sq_sum[name].sqrt())
      self._sq_sum[name] = torch.zeros((), device=self.device)

  def _watch(self) -> None:
    """Gradient histograms on W&B, once its run exists (the runner starts it in learn())."""
    self._watching = True
    if wandb is None or wandb.run is None:
      return
    updates_per_iteration = self.num_learning_epochs * self.num_mini_batches
    wandb.watch(
      list(self._nets.values()), log="gradients", log_freq=self.histogram_interval * updates_per_iteration
    )

  def update(self) -> dict[str, float]:
    if not self._watching:
      self._watch()
    for name in self._nets:
      self._norms[name].clear()
    loss_dict = super().update()
    for name in self._nets:
      if not self._norms[name]:
        continue
      norms = torch.stack(self._norms[name])  # One synchronization per network and iteration.
      loss_dict[f"grad_norm/{name}"] = norms.mean().item()
      loss_dict[f"grad_norm/{name}_max"] = norms.max().item()
      loss_dict[f"grad_clipped/{name}"] = (norms > self.max_grad_norm).float().mean().item()
    return loss_dict

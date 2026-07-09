"""Custom learning rate schedulers with warm restarts."""

import math
from collections import Counter, defaultdict
from typing import List, Optional

import torch
from torch.optim.lr_scheduler import _LRScheduler


class MultiStepLR_Restart(_LRScheduler):
    """MultiStep LR scheduler with periodic restarts.

    Restarts reset the learning rate to initial_lr * restart_weight at
    specified milestone iterations.

    Args:
        optimizer: Wrapped optimizer.
        milestones: List of iteration milestones for LR decay.
        restarts: List of iterations at which to restart LR.
        weights: Weights applied to initial_lr at each restart.
        gamma: Multiplicative factor of LR decay.
        clear_state: If True, clear optimizer state on restart.
        last_epoch: The index of the last epoch.
    """

    def __init__(self, optimizer: torch.optim.Optimizer,
                 milestones: List[int],
                 restarts: Optional[List[int]] = None,
                 weights: Optional[List[float]] = None,
                 gamma: float = 0.1,
                 clear_state: bool = False,
                 last_epoch: int = -1):
        self.milestones = Counter(milestones)
        self.gamma = gamma
        self.clear_state = clear_state
        self.restarts = restarts if restarts else [0]
        self.restarts = [v + 1 for v in self.restarts]
        self.restart_weights = weights if weights else [1]
        assert len(self.restarts) == len(self.restart_weights), (
            'restarts and their weights do not match.')
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> List[float]:
        if self.last_epoch in self.restarts:
            if self.clear_state:
                self.optimizer.state = defaultdict(dict)
            weight = self.restart_weights[
                self.restarts.index(self.last_epoch)]
            return [
                group['initial_lr'] * weight
                for group in self.optimizer.param_groups]
        if self.last_epoch not in self.milestones:
            return [group['lr'] for group in self.optimizer.param_groups]
        return [
            group['lr'] * self.gamma ** self.milestones[self.last_epoch]
            for group in self.optimizer.param_groups]


class CosineAnnealingLR_Restart(_LRScheduler):
    """Cosine annealing LR scheduler with warm restarts.

    Args:
        optimizer: Wrapped optimizer.
        T_period: List of period lengths for each cycle.
        restarts: List of iterations at which to restart.
        weights: Weights applied to initial_lr at each restart.
        eta_min: Minimum learning rate.
        last_epoch: The index of the last epoch.
    """

    def __init__(self, optimizer: torch.optim.Optimizer,
                 T_period: List[int],
                 restarts: Optional[List[int]] = None,
                 weights: Optional[List[float]] = None,
                 eta_min: float = 0.0,
                 last_epoch: int = -1):
        self.T_period = T_period
        self.T_max = self.T_period[0]
        self.eta_min = eta_min
        self.restarts = restarts if restarts else [0]
        self.restarts = [v + 1 for v in self.restarts]
        self.restart_weights = weights if weights else [1]
        self.last_restart = 0
        assert len(self.restarts) == len(self.restart_weights), (
            'restarts and their weights do not match.')
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> List[float]:
        if self.last_epoch == 0:
            return self.base_lrs
        elif self.last_epoch in self.restarts:
            self.last_restart = self.last_epoch
            self.T_max = self.T_period[
                self.restarts.index(self.last_epoch) + 1]
            weight = self.restart_weights[
                self.restarts.index(self.last_epoch)]
            return [
                group['initial_lr'] * weight
                for group in self.optimizer.param_groups]
        elif (self.last_epoch - self.last_restart - 1 - self.T_max) % (
                2 * self.T_max) == 0:
            return [
                group['lr'] + (base_lr - self.eta_min)
                * (1 - math.cos(math.pi / self.T_max)) / 2
                for base_lr, group in zip(
                    self.base_lrs, self.optimizer.param_groups)]
        return [
            (1 + math.cos(
                math.pi * (self.last_epoch - self.last_restart)
                / self.T_max))
            / (1 + math.cos(
                math.pi * (
                    (self.last_epoch - self.last_restart) - 1)
                / self.T_max))
            * (group['lr'] - self.eta_min) + self.eta_min
            for group in self.optimizer.param_groups]

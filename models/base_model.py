"""Abstract base model providing common training utilities."""

import os
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Union

import torch
import torch.nn as nn
from torch.nn.parallel import DataParallel, DistributedDataParallel


class BaseModel:
    """Base class for all models in the FourLLIE framework.

    Provides common functionality for training, saving, loading, and
    learning rate management.

    Args:
        opt: Configuration dictionary.
    """

    def __init__(self, opt: Dict[str, Any]) -> None:
        self.opt = opt
        self.device = torch.device(
            'cuda' if opt['gpu_ids'] is not None else 'cpu')
        self.is_train = opt['is_train']
        self.schedulers: List = []
        self.optimizers: List = []

    def feed_data(self, data: Dict) -> None:
        """Feed a batch of data to the model."""
        pass

    def optimize_parameters(self) -> None:
        """Run one optimization step."""
        pass

    def get_current_visuals(self) -> OrderedDict:
        """Return current visual results for logging."""
        pass

    def get_current_losses(self) -> OrderedDict:
        """Return current loss values."""
        pass

    def print_network(self) -> None:
        """Print network architecture to logger."""
        pass

    def save(self, label: Union[int, str]) -> None:
        """Save model checkpoint."""
        pass

    def load(self) -> None:
        """Load pretrained weights."""
        pass

    def _set_lr(self, lr_groups_l: List[List[float]]) -> None:
        """Set learning rate for warmup.

        Args:
            lr_groups_l: List of LR groups, one per optimizer.
        """
        for optimizer, lr_groups in zip(self.optimizers, lr_groups_l):
            for param_group, lr in zip(optimizer.param_groups, lr_groups):
                param_group['lr'] = lr

    def _get_init_lr(self) -> List[List[float]]:
        """Get the initial learning rate set by the scheduler.

        Returns:
            List of initial LR values per optimizer, per param group.
        """
        init_lr_groups_l = []
        for optimizer in self.optimizers:
            init_lr_groups_l.append(
                [v['initial_lr'] for v in optimizer.param_groups])
        return init_lr_groups_l

    def update_learning_rate(self, cur_iter: int,
                             warmup_iter: int = -1) -> None:
        """Step schedulers and apply warmup if active.

        Args:
            cur_iter: Current training iteration.
            warmup_iter: Iterations for linear LR warmup. -1 disables.
        """
        for scheduler in self.schedulers:
            scheduler.step()
        if cur_iter < warmup_iter:
            init_lr_g_l = self._get_init_lr()
            warm_up_lr_l = []
            for init_lr_g in init_lr_g_l:
                warm_up_lr_l.append(
                    [v / warmup_iter * cur_iter for v in init_lr_g])
            self._set_lr(warm_up_lr_l)

    def get_current_learning_rate(self) -> List[float]:
        """Return current learning rates from the first optimizer."""
        return [
            param_group['lr']
            for param_group in self.optimizers[0].param_groups]

    def get_network_description(
        self, network: nn.Module
    ) -> tuple:
        """Get string representation and parameter count of a network.

        Args:
            network: PyTorch module.

        Returns:
            Tuple of (network_str, num_parameters).
        """
        if isinstance(network, (DataParallel, DistributedDataParallel)):
            network = network.module
        return (
            str(network),
            sum(map(lambda x: x.numel(), network.parameters())))

    def save_network(self, network: nn.Module, network_label: str,
                     iter_label: Union[int, str]) -> None:
        """Save network weights to disk.

        Args:
            network: PyTorch module to save.
            network_label: Label for the filename (e.g., 'G').
            iter_label: Iteration number or label.
        """
        save_filename = '{}_{}.pth'.format(iter_label, network_label)
        save_path = os.path.join(self.opt['path']['models'], save_filename)
        if isinstance(network, (DataParallel, DistributedDataParallel)):
            network = network.module
        state_dict = network.state_dict()
        for key in state_dict:
            state_dict[key] = state_dict[key].cpu()
        torch.save(state_dict, save_path)

    def load_network(self, load_path: str, network: nn.Module,
                     strict: bool = True) -> None:
        """Load network weights from disk.

        Args:
            load_path: Path to the checkpoint file.
            network: PyTorch module to load weights into.
            strict: Whether to require exact key matching.
        """
        if isinstance(network, (DataParallel, DistributedDataParallel)):
            network = network.module
        load_net = torch.load(load_path)
        load_net_clean = OrderedDict()
        for k, v in load_net.items():
            if k.startswith('module.'):
                load_net_clean[k[7:]] = v
            else:
                load_net_clean[k] = v
        network.load_state_dict(load_net_clean, strict=strict)
        del load_net
        del load_net_clean

    def save_training_state(self, epoch: int, iter_step: int) -> None:
        """Save full training state for resuming.

        Args:
            epoch: Current epoch number.
            iter_step: Current iteration number.
        """
        state = {
            'epoch': epoch,
            'iter': iter_step,
            'schedulers': [],
            'optimizers': [],
        }
        for s in self.schedulers:
            state['schedulers'].append(s.state_dict())
        for o in self.optimizers:
            state['optimizers'].append(o.state_dict())
        save_filename = '{}.state'.format(iter_step)
        save_path = os.path.join(
            self.opt['path']['training_state'], save_filename)
        torch.save(state, save_path)

    def resume_training(self, resume_state: Dict) -> None:
        """Resume optimizers and schedulers from saved state.

        Args:
            resume_state: Dictionary with 'optimizers' and 'schedulers' keys.

        Raises:
            AssertionError: If saved and current optimizer/scheduler counts
                do not match.
        """
        resume_optimizers = resume_state['optimizers']
        resume_schedulers = resume_state['schedulers']
        assert len(resume_optimizers) == len(self.optimizers), (
            'Wrong lengths of optimizers')
        assert len(resume_schedulers) == len(self.schedulers), (
            'Wrong lengths of schedulers')
        for i, o in enumerate(resume_optimizers):
            self.optimizers[i].load_state_dict(o)
        for i, s in enumerate(resume_schedulers):
            self.schedulers[i].load_state_dict(s)

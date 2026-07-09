"""Core enhancement model with two-phase training pipeline.

Phase 1: Fourier-domain amplitude enhancement.
Phase 2: Spatial-frequency refinement with IR and gradient priors.
"""

import logging
from collections import OrderedDict
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from torch.nn.parallel import DataParallel, DistributedDataParallel
import torch.nn.functional as F
import yaml

import models.lr_scheduler as lr_scheduler
import models.networks as networks
from models.base_model import BaseModel
from models.loss import CharbonnierLoss, SSIM, VGGLoss

logger = logging.getLogger('base')


class enhancement_model(BaseModel):
    """Two-phase low-light image enhancement model.

    Phase 1 performs global amplitude enhancement in the Fourier domain.
    Phase 2 refines the result using IR priors (from a pretrained MUNIT
    thermal-to-RGB translator) and gradient priors (Sobel-based edge
    extraction).

    Args:
        opt: Configuration dictionary.
    """

    def __init__(self, opt: Dict[str, Any]) -> None:
        super(enhancement_model, self).__init__(opt)

        if opt['dist']:
            self.rank = torch.distributed.get_rank()
        else:
            self.rank = -1
        train_opt = opt['train']

        # Depth Anything was experimented with but is not active in the
        # current training configuration. See the commented block below
        # for reference:
        #   encoder = 'vitb'
        #   self.depth_anything = DepthAnything(model_configs[encoder])
        #   self.depth_anything.load_state_dict(torch.load(...))

        # ---- IR translation network (MUNIT) ----
        def _get_config(config: str) -> Dict[str, Any]:
            with open(config, 'r') as stream:
                return yaml.load(stream, Loader=yaml.FullLoader)

        ir_config_path = opt['path'].get(
            'ir_config', 'IR_module/tir2rgb_folder.yaml')
        ir_config = _get_config(ir_config_path)

        self.ir_net = self._build_ir_net(
            ir_config,
            weights_path=opt['path'].get(
                'ir_weights', 'IR_module/translation_weights.pt'))
        self.encode = self.ir_net.gen_b.encode
        self.decode = self.ir_net.gen_a.decode

        # Generate a fixed style code for IR translation.
        state = torch.random.get_rng_state()
        torch.manual_seed(1)
        style = torch.randn(30, 8, 1, 1, device='cuda')
        self.s = style[4].unsqueeze(0)
        torch.random.set_rng_state(state)

        # ---- Generator network ----
        self.netG = networks.define_G(opt).to(self.device)
        if opt['dist']:
            self.netG = DistributedDataParallel(
                self.netG, device_ids=[torch.cuda.current_device()])
        else:
            self.netG = DataParallel(self.netG)

        self.print_network()
        self.load()

        if self.is_train:
            self.netG.train()
            self._init_losses(train_opt)
            self._init_optimizer(train_opt)
            self.log_dict = OrderedDict()

    def _build_ir_net(self, ir_config: Dict[str, Any],
                      weights_path: str) -> nn.Module:
        """Load the pretrained MUNIT IR translation network.

        Args:
            ir_config: MUNIT hyperparameters.
            weights_path: Path to pretrained weights.

        Returns:
            Loaded MUNIT_Trainer in eval mode.
        """
        from IR_module.ir_net import MUNIT_Trainer
        net = MUNIT_Trainer(ir_config)
        state_dict = torch.load(weights_path)
        net.eval()
        net.gen_a.load_state_dict(state_dict['a'])
        net.gen_b.load_state_dict(state_dict['b'])
        net.to(self.device)
        return net

    def _init_losses(self, train_opt: Dict[str, Any]) -> None:
        """Set up loss functions.

        Args:
            train_opt: Training configuration sub-dictionary.
        """
        loss_type = train_opt['pixel_criterion']
        if loss_type == 'l1':
            self.cri_pix = nn.L1Loss().to(self.device)
        elif loss_type == 'l2':
            self.cri_pix = nn.MSELoss(reduction='sum').to(self.device)
        elif loss_type == 'cb':
            self.cri_pix = CharbonnierLoss().to(self.device)
        else:
            raise NotImplementedError(
                'Loss type [{:s}] is not recognized.'.format(loss_type))
        self.l_pix_w = train_opt['pixel_weight']

        self.cri_pix_ill = nn.MSELoss(reduction='sum').to(self.device)
        self.cri_pix_ill2 = nn.MSELoss(reduction='sum').to(self.device)
        self.ssim_loss = SSIM()
        self.cri_vgg = VGGLoss()

    def _init_optimizer(self, train_opt: Dict[str, Any]) -> None:
        """Set up optimizer and LR scheduler.

        Args:
            train_opt: Training configuration sub-dictionary.
        """
        wd_G = train_opt.get('weight_decay_G', 0) or 0

        if train_opt['ft_tsa_only']:
            normal_params = []
            tsa_fusion_params = []
            for k, v in self.netG.named_parameters():
                if v.requires_grad:
                    if 'tsa_fusion' in k:
                        tsa_fusion_params.append(v)
                    else:
                        normal_params.append(v)
                else:
                    if self.rank <= 0:
                        logger.warning(
                            'Params [{:s}] will not optimize.'.format(k))
            optim_params = [
                {'params': normal_params, 'lr': train_opt['lr_G']},
                {'params': tsa_fusion_params, 'lr': train_opt['lr_G']},
            ]
        else:
            optim_params = []
            for k, v in self.netG.named_parameters():
                if v.requires_grad:
                    optim_params.append(v)
                else:
                    if self.rank <= 0:
                        logger.warning(
                            'Params [{:s}] will not optimize.'.format(k))

        self.optimizer_G = torch.optim.Adam(
            optim_params, lr=train_opt['lr_G'], weight_decay=wd_G,
            betas=(train_opt['beta1'], train_opt['beta2']))
        self.optimizers.append(self.optimizer_G)

        # ---- LR schedulers ----
        if train_opt['lr_scheme'] == 'MultiStepLR':
            for optimizer in self.optimizers:
                self.schedulers.append(lr_scheduler.MultiStepLR_Restart(
                    optimizer, train_opt['lr_steps'],
                    restarts=train_opt['restarts'],
                    weights=train_opt['restart_weights'],
                    gamma=train_opt['lr_gamma'],
                    clear_state=train_opt['clear_state']))
        elif train_opt['lr_scheme'] == 'CosineAnnealingLR_Restart':
            for optimizer in self.optimizers:
                self.schedulers.append(
                    lr_scheduler.CosineAnnealingLR_Restart(
                        optimizer, train_opt['T_period'],
                        eta_min=train_opt['eta_min'],
                        restarts=train_opt['restarts'],
                        weights=train_opt['restart_weights']))
        else:
            raise NotImplementedError(
                'Scheduler [{:s}] not implemented.'.format(
                    train_opt['lr_scheme']))

    def predict_ir(self, input_images: torch.Tensor) -> torch.Tensor:
        """Translate an RGB image to IR domain via the MUNIT generator.

        Args:
            input_images: RGB tensor of shape (B, 3, H, W).

        Returns:
            IR-translated tensor of shape (B, 3, H, W).
        """
        with torch.no_grad():
            b, height, width = (
                input_images.shape[0],
                input_images.shape[2],
                input_images.shape[3],
            )
            content, _ = self.encode(input_images)
            ir = []
            for i in range(b):
                ir_unit = self.decode(content[i:i + 1], self.s)
                ir_unit = (ir_unit + 1) / 2.0
                ir.append(ir_unit)
            ir = torch.cat(ir, dim=0)
            return ir[:, :, :height, :width]

    def gradient_extra(self, image: torch.Tensor) -> torch.Tensor:
        """Extract gradient magnitude using Sobel operators.

        Args:
            image: RGB tensor of shape (B, C, H, W).

        Returns:
            Gradient magnitude tensor of shape (B, C, H, W).
        """
        sobel_x = torch.tensor(
            [[1, 0, -1], [2, 0, -2], [1, 0, -1]],
            dtype=torch.float32, device=image.device).view(1, 1, 3, 3)
        sobel_y = torch.tensor(
            [[1, 2, 1], [0, 0, 0], [-1, -2, -1]],
            dtype=torch.float32, device=image.device).view(1, 1, 3, 3)

        sobel_x = sobel_x.expand(image.shape[1], -1, -1, -1)
        sobel_y = sobel_y.expand(image.shape[1], -1, -1, -1)

        grad_x = F.conv2d(
            image, sobel_x, padding=1, groups=image.shape[1])
        grad_y = F.conv2d(
            image, sobel_y, padding=1, groups=image.shape[1])

        return torch.sqrt(grad_x ** 2 + grad_y ** 2)

    def feed_data(self, data: Dict, need_GT: bool = True) -> None:
        """Load a batch of data onto the device.

        Args:
            data: Dictionary with keys 'LQs', 'nf', and optionally 'GT'.
            need_GT: If True, load ground truth as well.
        """
        self.var_L = data['LQs'].to(self.device)
        self.nf = data['nf'].to(self.device)
        if need_GT:
            self.real_H = data['GT'].to(self.device)

    def set_params_lr_zero(self) -> None:
        """Zero out the LR of the first param group (freeze normal params)."""
        self.optimizers[0].param_groups[0]['lr'] = 0

    def set_requires_grad(self, module: Optional[nn.Module],
                          flag: bool = True) -> None:
        """Enable or disable gradient computation for a module.

        Args:
            module: PyTorch module or None.
            flag: If True, enable gradients; if False, freeze.
        """
        if module is None:
            return
        for p in module.parameters():
            p.requires_grad = flag

    def optimize_parameters(self, step: int) -> None:
        """Run one training step (Phase 1 + Phase 2).

        Args:
            step: Current training iteration (unused currently, but
                reserved for loss scheduling).
        """
        self.optimizer_G.zero_grad()

        # Phase 1: Amplitude enhancement.
        self.fake_H_s1 = self.netG.module.phase1(self.var_L)

        # Extract IR and gradient priors from the Phase 1 output.
        ir = self.predict_ir(self.fake_H_s1)
        gradient = self.gradient_extra(self.fake_H_s1)

        # Phase 2: Spatial-frequency refinement.
        self.fake_H = self.netG.module.phase2(self.var_L, ir, gradient)

        l_pix = self.l_pix_w * self.cri_pix(self.fake_H, self.real_H)
        l_ssim = (1 - self.ssim_loss(self.fake_H, self.real_H)) * 0.3
        l_final = l_pix + l_ssim

        l_final.backward()
        torch.nn.utils.clip_grad_norm_(self.netG.parameters(), 0.01)
        self.optimizer_G.step()

        self.log_dict['l_pix'] = l_pix.item()
        self.log_dict['l_ssim'] = l_ssim.item()

    def test(self) -> None:
        """Run inference with reflect-padding to handle arbitrary sizes.

        Pads input to multiples of 32 (the network's stride), runs both
        phases, then crops back to the original resolution.
        """
        self.netG.eval()
        with torch.no_grad():
            _, _, h, w = self.var_L.size()
            multiplier = 32

            pad_h = (multiplier - h % multiplier) % multiplier
            pad_w = (multiplier - w % multiplier) % multiplier

            if pad_h != 0 or pad_w != 0:
                self.var_L = F.pad(
                    self.var_L, (0, pad_w, 0, pad_h), 'reflect')

            # Extract priors from original input.
            self.origin_ir = self.predict_ir(self.var_L)
            self.origin_gradient = self.gradient_extra(self.var_L)

            # Phase 1.
            self.fake_H_s1 = self.netG.module.phase1(self.var_L)

            # Extract priors from Phase 1 output.
            self.ir = self.predict_ir(self.fake_H_s1)
            self.gradient = self.gradient_extra(self.fake_H_s1)

            # GT priors (for visualization).
            if hasattr(self, 'real_H'):
                self.gt_ir = self.predict_ir(self.real_H)
                self.gt_gradient = self.gradient_extra(self.real_H)

            # Phase 2.
            self.fake_H = self.netG.module.phase2(
                self.var_L, self.ir, self.gradient)

            # Crop back to original resolution.
            if pad_h != 0 or pad_w != 0:
                self.fake_H = self.fake_H[:, :, :h, :w]
                self.fake_H_s1 = self.fake_H_s1[:, :, :h, :w]
                self.var_L = self.var_L[:, :, :h, :w]

        self.netG.train()

    def get_current_log(self) -> OrderedDict:
        """Return the current loss log dictionary."""
        return self.log_dict

    def get_current_visuals(self, need_GT: bool = True) -> OrderedDict:
        """Return current visual results for saving/logging.

        Explicitly deletes tensors after extraction to free GPU memory
        before the next forward pass.

        Args:
            need_GT: If True, include ground truth in output.

        Returns:
            OrderedDict of CPU tensors keyed by output name.
        """
        out_dict = OrderedDict()
        out_dict['LQ'] = self.var_L.detach()[0].float().cpu()
        out_dict['rlt'] = self.fake_H.detach()[0].float().cpu()
        out_dict['rlt_s1'] = self.fake_H_s1.detach()[0].float().cpu()
        out_dict['ir'] = self.ir.detach()[0].float().cpu()
        out_dict['gradient'] = self.gradient.detach()[0].float().cpu()
        out_dict['origin_ir'] = self.origin_ir.detach()[0].float().cpu()
        out_dict['origin_gradient'] = (
            self.origin_gradient.detach()[0].float().cpu())
        out_dict['gt_ir'] = self.gt_ir.detach()[0].float().cpu()
        out_dict['gt_gradient'] = (
            self.gt_gradient.detach()[0].float().cpu())
        if need_GT:
            out_dict['GT'] = self.real_H.detach()[0].float().cpu()

        # Free GPU memory before the next batch.
        del self.real_H
        del self.var_L
        del self.fake_H
        del self.ir
        del self.gradient
        del self.origin_ir
        del self.origin_gradient
        del self.gt_ir
        del self.gt_gradient
        torch.cuda.empty_cache()
        return out_dict

    def print_network(self) -> None:
        """Log network architecture and parameter count."""
        s, n = self.get_network_description(self.netG)
        if isinstance(self.netG, DataParallel):
            net_struc_str = '{} - {}'.format(
                self.netG.__class__.__name__,
                self.netG.module.__class__.__name__)
        else:
            net_struc_str = '{}'.format(self.netG.__class__.__name__)
        if self.rank <= 0:
            logger.info(
                'Network G structure: {}, with parameters: {:,d}'.format(
                    net_struc_str, n))
            logger.info(s)

    def load(self) -> None:
        """Load pretrained generator weights if specified in config."""
        load_path_G = self.opt['path']['pretrain_model_G']
        if load_path_G is not None:
            logger.info(
                'Loading model for G [{:s}] ...'.format(load_path_G))
            self.load_network(
                load_path_G, self.netG, self.opt['path']['strict_load'])

    def save(self, iter_label: int) -> None:
        """Save generator checkpoint.

        Args:
            iter_label: Iteration number for the checkpoint filename.
        """
        self.save_network(self.netG, 'G', iter_label)

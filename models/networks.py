"""Network definition factory for the FourLLIE framework."""

import torch.nn as nn
import models.archs.FourLLIE_Depth as FourLLIE


def define_G(opt: dict) -> nn.Module:
    """Instantiate the generator network based on configuration.

    Args:
        opt: Configuration dictionary containing 'network_G' with key
            'which_model_G'.

    Returns:
        An nn.Module generator instance.

    Raises:
        NotImplementedError: If the requested model is not recognized.
    """
    opt_net = opt['network_G']
    which_model = opt_net['which_model_G']

    if which_model == 'FourLLIE':
        netG = FourLLIE.FourLLIE(nf=opt_net['nf'])
    else:
        raise NotImplementedError(
            'Generator model [{:s}] not recognized'.format(which_model))

    return netG

"""Configuration parser for FourLLIE experiments."""

import logging
import os
import os.path as osp
from typing import Any, Dict, Union

import yaml
from utils.util import OrderedYaml

Loader, Dumper = OrderedYaml()


def parse(opt_path: str, is_train: bool = True) -> Dict[str, Any]:
    """Parse a YAML configuration file and prepare options.

    Args:
        opt_path: Path to the YAML configuration file.
        is_train: Whether this is a training configuration.

    Returns:
        Configuration dictionary with paths, dataset, and network settings.
    """
    with open(opt_path, mode='r') as f:
        opt = yaml.load(f, Loader=Loader)

    gpu_list = ','.join(str(x) for x in opt['gpu_ids'])
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu_list
    print('export CUDA_VISIBLE_DEVICES=' + gpu_list)

    opt['is_train'] = is_train
    if opt['distortion'] == 'sr':
        scale = opt['scale']

    # ---- datasets ----
    for phase, dataset in opt['datasets'].items():
        phase_name = phase.split('_')[0]
        dataset['phase'] = phase_name
        if opt['distortion'] == 'sr':
            dataset['scale'] = scale
        is_lmdb = False
        if dataset.get('dataroot_GT', None) is not None:
            dataset['dataroot_GT'] = osp.expanduser(
                dataset['dataroot_GT'])
            if dataset['dataroot_GT'].endswith('lmdb'):
                is_lmdb = True
        if dataset.get('dataroot_LQ', None) is not None:
            dataset['dataroot_LQ'] = osp.expanduser(
                dataset['dataroot_LQ'])
            if dataset['dataroot_LQ'].endswith('lmdb'):
                is_lmdb = True
        dataset['data_type'] = 'lmdb' if is_lmdb else 'img'

    # ---- paths ----
    for key, path in opt['path'].items():
        if path and key in opt['path'] and key != 'strict_load':
            opt['path'][key] = osp.expanduser(path)
    if opt['path']['root'] is None:
        opt['path']['root'] = osp.abspath(
            osp.join(__file__, osp.pardir, osp.pardir))
    if is_train:
        experiments_root = osp.join(
            opt['path']['root'], 'experiments', opt['name'])
        opt['path']['experiments_root'] = experiments_root
        opt['path']['models'] = osp.join(experiments_root, 'models')
        opt['path']['training_state'] = osp.join(
            experiments_root, 'training_state')
        opt['path']['log'] = experiments_root
        opt['path']['val_images'] = osp.join(
            experiments_root, 'val_images')

        if 'debug' in opt['name']:
            opt['train']['val_freq'] = 8
            opt['logger']['print_freq'] = 1
            opt['logger']['save_checkpoint_freq'] = 8
    else:
        results_root = osp.join(
            opt['path']['root'], 'results', opt['name'])
        opt['path']['results_root'] = results_root
        opt['path']['log'] = results_root

    # ---- network ----
    if opt['distortion'] == 'sr':
        opt['network_G']['scale'] = scale

    return opt


def dict2str(opt: Dict, indent_l: int = 1) -> str:
    """Convert a configuration dictionary to a formatted string for logging.

    Args:
        opt: Configuration dictionary.
        indent_l: Current indentation level.

    Returns:
        Formatted string representation.
    """
    msg = ''
    for k, v in opt.items():
        if isinstance(v, dict):
            msg += ' ' * (indent_l * 2) + k + ':[\n'
            msg += dict2str(v, indent_l + 1)
            msg += ' ' * (indent_l * 2) + ']\n'
        else:
            msg += ' ' * (indent_l * 2) + k + ': ' + str(v) + '\n'
    return msg


class NoneDict(dict):
    """Dictionary subclass that returns None for missing keys."""

    def __missing__(self, key: Any) -> None:
        return None


def dict_to_nonedict(opt: Union[Dict, list, Any]) -> Any:
    """Recursively convert a dict to NoneDict for safe missing-key access.

    Args:
        opt: A dict, list, or scalar value.

    Returns:
        The converted structure with NoneDict replacing all dicts.
    """
    if isinstance(opt, dict):
        new_opt = {}
        for key, sub_opt in opt.items():
            new_opt[key] = dict_to_nonedict(sub_opt)
        return NoneDict(**new_opt)
    elif isinstance(opt, list):
        return [dict_to_nonedict(sub_opt) for sub_opt in opt]
    else:
        return opt


def check_resume(opt: Dict, resume_iter: int) -> None:
    """Validate resume state paths and set pretrain_model paths accordingly.

    Args:
        opt: Configuration dictionary.
        resume_iter: Iteration at which training resumes.
    """
    logger = logging.getLogger('base')
    if opt['path']['resume_state']:
        if (opt['path'].get('pretrain_model_G', None) is not None
                or opt['path'].get('pretrain_model_D', None) is not None):
            logger.warning(
                'pretrain_model path will be ignored when resuming '
                'training.')

        opt['path']['pretrain_model_G'] = osp.join(
            opt['path']['models'], '{}_G.pth'.format(resume_iter))
        logger.info(
            'Set [pretrain_model_G] to '
            + opt['path']['pretrain_model_G'])
        if 'gan' in opt['model']:
            opt['path']['pretrain_model_D'] = osp.join(
                opt['path']['models'], '{}_D.pth'.format(resume_iter))
            logger.info(
                'Set [pretrain_model_D] to '
                + opt['path']['pretrain_model_D'])

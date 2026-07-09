"""Test/evaluation script for the FourLLIE low-light image enhancement model.

Computes PSNR, SSIM, and LPIPS metrics on test datasets and saves
intermediate outputs (stage1, stage2, IR, gradient maps, etc.).
"""

import argparse
import logging
import os.path as osp

import cv2
import lpips
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

import options.options as option
import utils.util as util
from data import create_dataloader, create_dataset
from models import create_model


def compute_metrics(psnr_rlt, ssim_rlt, lpips_rlt):
    """Compute per-folder and total average metrics.

    Args:
        psnr_rlt: Dict mapping folder name to list of PSNR values.
        ssim_rlt: Dict mapping folder name to list of SSIM values.
        lpips_rlt: Dict mapping folder name to list of LPIPS values.

    Returns:
        Tuple of (psnr_rlt_avg, psnr_total_avg,
                  ssim_rlt_avg, ssim_total_avg,
                  lpips_rlt_avg, lpips_total_avg).
    """
    psnr_rlt_avg = {}
    psnr_total_avg = 0.0
    for k, v in psnr_rlt.items():
        psnr_rlt_avg[k] = sum(v) / len(v)
        psnr_total_avg += psnr_rlt_avg[k]
    psnr_total_avg /= max(len(psnr_rlt), 1)

    ssim_rlt_avg = {}
    ssim_total_avg = 0.0
    for k, v in ssim_rlt.items():
        ssim_rlt_avg[k] = sum(v) / len(v)
        ssim_total_avg += ssim_rlt_avg[k]
    ssim_total_avg /= max(len(ssim_rlt), 1)

    lpips_rlt_avg = {}
    lpips_total_avg = 0.0
    for k, v in lpips_rlt.items():
        lpips_rlt_avg[k] = sum(v) / len(v)
        lpips_total_avg += lpips_rlt_avg[k]
    lpips_total_avg /= max(len(lpips_rlt), 1)

    return (psnr_rlt_avg, psnr_total_avg,
            ssim_rlt_avg, ssim_total_avg,
            lpips_rlt_avg, lpips_total_avg)


def main(opt: dict) -> None:
    """Run the evaluation pipeline.

    Args:
        opt: Configuration dictionary from the test YAML file.
    """
    save_imgs = True
    loss_fn_alex = lpips.LPIPS(net='alex').cuda()

    model = create_model(opt)
    save_folder = './results/{}'.format(opt['name'])

    subdirs = [
        'images/GT', 'images/output', 'images/output_s1', 'images/input',
        'images/ir', 'images/gradient', 'images/origin_ir',
        'images/origin_gradient', 'images/gt_ir', 'images/gt_gradient',
    ]
    for subdir in subdirs:
        util.mkdirs(osp.join(save_folder, subdir))

    GT_folder = osp.join(save_folder, 'images/GT')
    output_folder = osp.join(save_folder, 'images/output')
    output_folder_s1 = osp.join(save_folder, 'images/output_s1')
    input_folder = osp.join(save_folder, 'images/input')
    ir_folder = osp.join(save_folder, 'images/ir')
    gradient_folder = osp.join(save_folder, 'images/gradient')
    origin_ir_folder = osp.join(save_folder, 'images/origin_ir')
    origin_gradient_folder = osp.join(save_folder, 'images/origin_gradient')
    gt_ir_folder = osp.join(save_folder, 'images/gt_ir')
    gt_gradient_folder = osp.join(save_folder, 'images/gt_gradient')

    print('mkdir finish')

    util.setup_logger('base', save_folder, 'test', level=logging.INFO,
                      screen=True, tofile=True)
    logger = logging.getLogger('base')

    for phase, dataset_opt in opt['datasets'].items():
        val_set = create_dataset(dataset_opt)
        val_loader = create_dataloader(val_set, dataset_opt, opt, None)

        pbar = util.ProgressBar(len(val_loader))
        psnr_rlt = {}
        ssim_rlt = {}
        lpips_rlt = {}

        for val_data in val_loader:
            folder = val_data['folder'][0]
            idx_d = val_data['idx']

            for d in (psnr_rlt, ssim_rlt, lpips_rlt):
                if folder not in d:
                    d[folder] = []

            model.feed_data(val_data)
            model.test()
            visuals = model.get_current_visuals()

            rlt_img = util.tensor2img(visuals['rlt'])
            rlt_s1_img = util.tensor2img(visuals['rlt_s1'])
            gt_img = util.tensor2img(visuals['GT'])
            input_img = util.tensor2img(visuals['LQ'])
            ir = util.tensor2img(visuals['ir'])
            gradient = util.tensor2img(visuals['gradient'])
            origin_ir = util.tensor2img(visuals['origin_ir'])
            origin_gradient = util.tensor2img(visuals['origin_gradient'])
            gt_ir = util.tensor2img(visuals['gt_ir'])
            gt_gradient = util.tensor2img(visuals['gt_gradient'])

            if save_imgs:
                try:
                    tag = '{}.{}'.format(
                        val_data['folder'],
                        idx_d[0].replace('/', '-'))
                    cv2.imwrite(
                        osp.join(output_folder, '{}.png'.format(tag)),
                        rlt_img)
                    cv2.imwrite(
                        osp.join(GT_folder, '{}.png'.format(tag)), gt_img)
                    cv2.imwrite(
                        osp.join(output_folder_s1, '{}.png'.format(tag)),
                        rlt_s1_img)
                    cv2.imwrite(
                        osp.join(input_folder, '{}.png'.format(tag)),
                        input_img)
                    cv2.imwrite(
                        osp.join(ir_folder, '{}.png'.format(tag)), ir)
                    cv2.imwrite(
                        osp.join(gradient_folder, '{}.png'.format(tag)),
                        gradient)
                    cv2.imwrite(
                        osp.join(origin_ir_folder, '{}.png'.format(tag)),
                        origin_ir)
                    cv2.imwrite(
                        osp.join(origin_gradient_folder, '{}.png'.format(tag)),
                        origin_gradient)
                    cv2.imwrite(
                        osp.join(gt_ir_folder, '{}.png'.format(tag)), gt_ir)
                    cv2.imwrite(
                        osp.join(gt_gradient_folder, '{}.png'.format(tag)),
                        gt_gradient)
                except Exception as e:
                    logger.error(
                        f"Failed to save images for tag '{tag}': {e}")

            psnr = peak_signal_noise_ratio(rlt_img, gt_img)
            psnr_rlt[folder].append(psnr)

            ssim = structural_similarity(
                rlt_img, gt_img, channel_axis=-1, win_size=7)
            ssim_rlt[folder].append(ssim)

            img_t = torch.from_numpy(np.float32(rlt_img))
            gt_t = torch.from_numpy(np.float32(gt_img))
            img_t = img_t.permute(2, 0, 1).unsqueeze(0).cuda()
            gt_t = gt_t.permute(2, 0, 1).unsqueeze(0).cuda()
            lpips_val = loss_fn_alex(img_t, gt_t)
            lpips_val = lpips_val.detach().cpu().numpy().squeeze()
            lpips_rlt[folder].append(lpips_val)

            pbar.update('Test {} - {}'.format(folder, idx_d))

        (psnr_rlt_avg, psnr_total_avg,
         ssim_rlt_avg, ssim_total_avg,
         lpips_rlt_avg, lpips_total_avg) = compute_metrics(
            psnr_rlt, ssim_rlt, lpips_rlt)

        log_s = '# Validation # PSNR: {:.4e}:'.format(psnr_total_avg)
        for k, v in psnr_rlt_avg.items():
            log_s += ' {}: {:.4e}'.format(k, v)
        logger.info(log_s)

        log_s = '# Validation # SSIM: {:.4e}:'.format(ssim_total_avg)
        for k, v in ssim_rlt_avg.items():
            log_s += ' {}: {:.4e}'.format(k, v)
        logger.info(log_s)

        log_s = '# Validation # LPIPS: {:.4e}:'.format(lpips_total_avg)
        for k, v in lpips_rlt_avg.items():
            log_s += ' {}: {:.4e}'.format(k, v)
        logger.info(log_s)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '-opt', type=str, default='./options/test/LOLv2_real.yml',
        help='Path to options YAML file.')
    opt = option.parse(parser.parse_args().opt, is_train=False)
    opt = option.dict_to_nonedict(opt)
    main(opt)

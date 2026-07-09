"""Image I/O, augmentation, and color conversion utilities."""

import os
import math
import pickle
import random
import numpy as np
import glob
import torch
import cv2
from PIL import Image, ImageFile

####################
# Files & IO
####################

###################### get image path list ######################
IMG_EXTENSIONS = ['.jpg', '.JPG', '.jpeg', '.JPEG', '.png', '.PNG', '.ppm', '.PPM', '.bmp', '.BMP']

ImageFile.LOAD_TRUNCATED_IMAGES = True


def read_img_pil(env, path, size=None):
    """
    使用PIL读取图像，更健壮
    return: Numpy float32, HWC, BGR, [0,1] (保持与原OpenCV版本一致的BGR格式)
    """
    if env is None:  # 直接从文件读取
        try:
            # 检查文件是否存在
            if not os.path.exists(path):
                print(f"[ERROR] File not found: {path}")
                return None

            # 检查文件大小
            if os.path.getsize(path) == 0:
                print(f"[ERROR] Empty file: {path}")
                return None

            # 使用PIL读取图像
            with Image.open(path) as pil_img:
                # 转换为RGB格式（如果不是的话）
                if pil_img.mode != 'RGB':
                    if pil_img.mode == 'RGBA':
                        # 处理透明通道
                        pil_img = pil_img.convert('RGB')
                    elif pil_img.mode == 'L':
                        # 灰度图转RGB
                        pil_img = pil_img.convert('RGB')
                    else:
                        pil_img = pil_img.convert('RGB')

                # 调整大小
                if size is not None:
                    pil_img = pil_img.resize((size[0], size[1]), Image.LANCZOS)

                # 转换为numpy数组 (RGB格式)
                img_rgb = np.array(pil_img)

                # 转换为BGR格式以保持与原代码兼容
                img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

        except Exception as e:
            print(f"[ERROR] Failed to read image with PIL: {path}")
            print(f"[ERROR] Exception: {e}")

            # 回退到OpenCV
            try:
                print(f"[FALLBACK] Trying OpenCV for: {path}")
                img_bgr = cv2.imread(path, cv2.IMREAD_COLOR)
                if img_bgr is None:
                    print(f"[ERROR] OpenCV also failed: {path}")
                    return None
                if size is not None:
                    img_bgr = cv2.resize(img_bgr, (size[0], size[1]))
            except Exception as e2:
                print(f"[ERROR] OpenCV fallback failed: {e2}")
                return None
    else:
        # LMDB读取保持原样
        img_bgr = _read_img_lmdb(env, path, size)

    # 数据类型转换和归一化
    img_bgr = img_bgr.astype(np.float32) / 255.0

    # 确保是3维
    if img_bgr.ndim == 2:
        img_bgr = np.expand_dims(img_bgr, axis=2)

    # 处理4通道图像
    if img_bgr.shape[2] > 3:
        img_bgr = img_bgr[:, :, :3]

    return img_bgr


def read_img_ycrbr_pil(env, path, size=None):
    """
    使用PIL读取图像并转换为YCrCb格式
    return: Numpy float32, HWC, YCrCb, [0,1]
    """
    if env is None:
        try:
            # 检查文件
            if not os.path.exists(path):
                print(f"[ERROR] File not found: {path}")
                return None

            if os.path.getsize(path) == 0:
                print(f"[ERROR] Empty file: {path}")
                return None

            # 使用PIL读取
            with Image.open(path) as pil_img:
                # 转换为RGB
                if pil_img.mode != 'RGB':
                    pil_img = pil_img.convert('RGB')

                # 调整大小
                if size is not None:
                    pil_img = pil_img.resize((size[0], size[1]), Image.LANCZOS)

                # 转换为numpy数组
                img_rgb = np.array(pil_img)

                # RGB -> BGR -> YCrCb
                img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
                img_ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)

        except Exception as e:
            print(f"[ERROR] Failed to read image with PIL: {path}")
            print(f"[ERROR] Exception: {e}")

            # 回退到OpenCV
            try:
                print(f"[FALLBACK] Trying OpenCV for: {path}")
                img_bgr = cv2.imread(path, cv2.IMREAD_COLOR)
                if img_bgr is None:
                    print(f"[ERROR] OpenCV also failed: {path}")
                    return None

                if size is not None:
                    img_bgr = cv2.resize(img_bgr, (size[0], size[1]))

                img_ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)

            except Exception as e2:
                print(f"[ERROR] OpenCV fallback failed: {e2}")
                return None
    else:
        # LMDB读取 - 需要适配
        img_bgr = _read_img_lmdb(env, path, size)
        if img_bgr is None:
            return None
        img_ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)

    # 归一化
    img_ycrcb = img_ycrcb.astype(np.float32) / 255.0

    return img_ycrcb


def read_img_seq_pil(path, size=None):
    """
    使用PIL读取图像序列，更健壮的版本
    Args:
        path (list/str): 图像路径列表或文件夹路径
        size (tuple): 目标尺寸 (width, height)

    Returns:
        imgs (Tensor): size (T, C, H, W), RGB, [0, 1]
        img_ycrbr (Tensor): size (T, C, H, W), YCrCb, [0, 1]
    """
    # 获取图像路径列表
    if isinstance(path, list):
        img_path_l = path
    else:
        img_path_l = sorted(glob.glob(os.path.join(path, '*')))
        # 过滤掉非图像文件
        valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
        img_path_l = [p for p in img_path_l if os.path.splitext(p)[1].lower() in valid_extensions]

    if not img_path_l:
        print(f"[ERROR] No valid images found in: {path}")
        return None, None

    # 读取图像
    img_l = []
    img_ycrbr_l = []

    for i, img_path in enumerate(img_path_l):
        try:
            # 读取BGR格式图像
            img_bgr = read_img_pil(None, img_path, size)
            if img_bgr is None:
                print(f"[WARNING] Skipping failed image: {img_path}")
                continue

            # 读取YCrCb格式图像
            img_ycrcb = read_img_ycrbr_pil(None, img_path, size)
            if img_ycrcb is None:
                print(f"[WARNING] Skipping failed YCrCb conversion: {img_path}")
                continue

            img_l.append(img_bgr)
            img_ycrbr_l.append(img_ycrcb)

            # 进度提示
            if (i + 1) % 10 == 0:
                print(f"[INFO] Loaded {i + 1}/{len(img_path_l)} images")

        except Exception as e:
            print(f"[ERROR] Failed to process image {img_path}: {e}")
            continue

    if not img_l:
        print("[ERROR] No images were successfully loaded!")
        return None, None

    try:
        # 堆叠为numpy数组
        imgs = np.stack(img_l, axis=0)  # (T, H, W, C) BGR
        img_ycrbr = np.stack(img_ycrbr_l, axis=0)  # (T, H, W, C) YCrCb

        # BGR -> RGB 转换
        imgs = imgs[:, :, :, [2, 1, 0]]  # BGR -> RGB

        # 转换为Tensor格式 (T, C, H, W)
        imgs = torch.from_numpy(np.ascontiguousarray(np.transpose(imgs, (0, 3, 1, 2)))).float()
        img_ycrbr = torch.from_numpy(np.ascontiguousarray(np.transpose(img_ycrbr, (0, 3, 1, 2)))).float()

        return imgs, img_ycrbr

    except Exception as e:
        print(f"[ERROR] Failed to stack images: {e}")
        import traceback
        traceback.print_exc()
        return None, None








def flip(x, dim):
    indices = [slice(None)] * x.dim()
    indices[dim] = torch.arange(x.size(dim) - 1, -1, -1,
                                dtype=torch.long, device=x.device)
    return x[tuple(indices)]


def is_image_file(filename):
    return any(filename.endswith(extension) for extension in IMG_EXTENSIONS)


def _get_paths_from_images(path):
    """get image path list from image folder"""
    assert os.path.isdir(path), '{:s} is not a valid directory'.format(path)
    images = []
    for dirpath, _, fnames in sorted(os.walk(path)):
        for fname in sorted(fnames):
            if is_image_file(fname):
                img_path = os.path.join(dirpath, fname)
                images.append(img_path)
    assert images, '{:s} has no valid image file'.format(path)
    return images


def _get_paths_from_lmdb(dataroot):
    """get image path list from lmdb meta info"""
    meta_info = pickle.load(open(os.path.join(dataroot, 'meta_info.pkl'), 'rb'))
    paths = meta_info['keys']
    sizes = meta_info['resolution']
    if len(sizes) == 1:
        sizes = sizes * len(paths)
    return paths, sizes


def get_image_paths(data_type, dataroot):
    """get image path list
    support lmdb or image files"""
    paths, sizes = None, None
    if dataroot is not None:
        if data_type == 'lmdb':
            paths, sizes = _get_paths_from_lmdb(dataroot)
        elif data_type == 'img':
            paths = sorted(_get_paths_from_images(dataroot))
        else:
            raise NotImplementedError('data_type [{:s}] is not recognized.'.format(data_type))
    return paths, sizes


def glob_file_list(root):
    return sorted(glob.glob(os.path.join(root, '*')))


###################### read images ######################
def _read_img_lmdb(env, key, size):
    """read image from lmdb with key (w/ and w/o fixed size)
    size: (C, H, W) tuple"""
    with env.begin(write=False) as txn:
        buf = txn.get(key.encode('ascii'))
    img_flat = np.frombuffer(buf, dtype=np.uint8)
    C, H, W = size
    img = img_flat.reshape(H, W, C)
    return img


def read_img(env, path, size=None):
    """read image by cv2 or from lmdb
    return: Numpy float32, HWC, BGR, [0,1]"""
    if env is None:  # img
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            print(path)
        if size is not None:
            img = cv2.resize(img, (size[0], size[1]))
    else:
        img = _read_img_lmdb(env, path, size)

    img = img.astype(np.float32) / 255.
    if img.ndim == 2:
        img = np.expand_dims(img, axis=2)
    # some images have 4 channels
    if img.shape[2] > 3:
        img = img[:, :, :3]
    return img

def read_img_ycrbr(env, path, size=None):
    """read image by cv2 or from lmdb
    return: Numpy float32, HWC, BGR, [0,1]"""
    if env is None:  # img
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        img_ycrbr = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        if img is None:
            print(path)
        if size is not None:
            img = cv2.resize(img, (size[0], size[1]))
    else:
        img = _read_img_lmdb(env, path, size)

    img_ycrbr = img_ycrbr.astype(np.float32) / 255.
    return img_ycrbr


def read_img2(env, path, size=None):
    """read image by cv2 or from lmdb
    return: Numpy float32, HWC, BGR, [0,1]"""
    if env is None:  # img
        img = np.load(path)
        if img is None:
            print(path)
        if size is not None:
            img = cv2.resize(img, (size[0], size[1]))
            # img = cv2.resize(img, size)
    else:
        img = _read_img_lmdb(env, path, size)
    img = img.astype(np.float32) / 255.
    if img.ndim == 2:
        img = np.expand_dims(img, axis=2)
    # some images have 4 channels
    if img.shape[2] > 3:
        img = img[:, :, :3]
    return img


def read_img_seq(path, size=None):
    """Read a sequence of images from a given folder path
    Args:
        path (list/str): list of image paths/image folder path

    Returns:
        imgs (Tensor): size (T, C, H, W), RGB, [0, 1]
    """
    # print(path)
    if type(path) is list:
        img_path_l = path
    else:
        img_path_l = sorted(glob.glob(os.path.join(path, '*')))

    img_l = [read_img(None, v, size) for v in img_path_l]
    img_ycrbr = [read_img_ycrbr(None, v, size) for v in img_path_l]
    # stack to Torch tensor
    imgs = np.stack(img_l, axis=0)
    img_ycrbr = np.stack(img_ycrbr,axis=0)
    try:
        imgs = imgs[:, :, :, [2, 1, 0]]
    except Exception:
        import ipdb; ipdb.set_trace()
    imgs = torch.from_numpy(np.ascontiguousarray(np.transpose(imgs, (0, 3, 1, 2)))).float()
    img_ycrbr = torch.from_numpy(np.ascontiguousarray(np.transpose(img_ycrbr, (0, 3, 1, 2)))).float()
    return imgs, img_ycrbr


def read_img_seq2(path, size=None):
    """Read a sequence of images from a given folder path
    Args:
        path (list/str): list of image paths/image folder path

    Returns:
        imgs (Tensor): size (T, C, H, W), RGB, [0, 1]
    """
    # print(path)
    if type(path) is list:
        img_path_l = path
    else:
        img_path_l = sorted(glob.glob(os.path.join(path, '*')))

    img_l = [read_img2(None, v, size) for v in img_path_l]
    # stack to Torch tensor
    imgs = np.stack(img_l, axis=0)
    try:
        imgs = imgs[:, :, :, [2, 1, 0]]
    except Exception:
        import ipdb; ipdb.set_trace()
    imgs = torch.from_numpy(np.ascontiguousarray(np.transpose(imgs, (0, 3, 1, 2)))).float()
    return imgs




def index_generation(crt_i, max_n, N, padding='reflection'):
    """Generate an index list for reading N frames from a sequence of images
    Args:
        crt_i (int): current center index
        max_n (int): max number of the sequence of images (calculated from 1)
        N (int): reading N frames
        padding (str): padding mode, one of replicate | reflection | new_info | circle
            Example: crt_i = 0, N = 5
            replicate: [0, 0, 0, 1, 2]
            reflection: [2, 1, 0, 1, 2]
            new_info: [4, 3, 0, 1, 2]
            circle: [3, 4, 0, 1, 2]

    Returns:
        return_l (list [int]): a list of indexes
    """
    max_n = max_n - 1
    n_pad = N // 2
    return_l = []

    for i in range(crt_i - n_pad, crt_i + n_pad + 1):
        if i < 0:
            if padding == 'replicate':
                add_idx = 0
            elif padding == 'reflection':
                add_idx = -i
            elif padding == 'new_info':
                add_idx = (crt_i + n_pad) + (-i)
            elif padding == 'circle':
                add_idx = N + i
            else:
                raise ValueError('Wrong padding mode')
        elif i > max_n:
            if padding == 'replicate':
                add_idx = max_n
            elif padding == 'reflection':
                add_idx = max_n * 2 - i
            elif padding == 'new_info':
                add_idx = (crt_i - n_pad) - (i - max_n)
            elif padding == 'circle':
                add_idx = i - N
            else:
                raise ValueError('Wrong padding mode')
        else:
            add_idx = i
        return_l.append(add_idx)
    return return_l


####################
# image processing
# process on numpy image
####################


def augment(img_list, hflip=True, rot=True):
    """horizontal flip OR rotate (0, 90, 180, 270 degrees)"""
    hflip = hflip and random.random() < 0.5
    vflip = rot and random.random() < 0.5
    rot90 = rot and random.random() < 0.5

    def _augment(img):
        if hflip:
            img = img[:, ::-1, :]
        if vflip:
            img = img[::-1, :, :]
        if rot90:
            # import pdb; pdb.set_trace()
            img = img.transpose(1, 0, 2)
        return img

    return [_augment(img) for img in img_list]



def augment_torch(img_list, hflip=True, rot=True):
    """horizontal flip OR rotate (0, 90, 180, 270 degrees)"""
    hflip = hflip and random.random() < 0.5
    vflip = rot and random.random() < 0.5
    # rot90 = rot and random.random() < 0.5

    def _augment(img):
        if hflip:
            img = flip(img, 2)
        if vflip:
            img = flip(img, 1)
        # if rot90:
        #     # import pdb; pdb.set_trace()
        #     img = img.transpose(1, 0, 2)
        return img

    return [_augment(img) for img in img_list]


def augment_flow(img_list, flow_list, hflip=True, rot=True):
    """horizontal flip OR rotate (0, 90, 180, 270 degrees) with flows"""
    hflip = hflip and random.random() < 0.5
    vflip = rot and random.random() < 0.5
    rot90 = rot and random.random() < 0.5

    def _augment(img):
        if hflip:
            img = img[:, ::-1, :]
        if vflip:
            img = img[::-1, :, :]
        if rot90:
            img = img.transpose(1, 0, 2)
        return img

    def _augment_flow(flow):
        if hflip:
            flow = flow[:, ::-1, :]
            flow[:, :, 0] *= -1
        if vflip:
            flow = flow[::-1, :, :]
            flow[:, :, 1] *= -1
        if rot90:
            flow = flow.transpose(1, 0, 2)
            flow = flow[:, :, [1, 0]]
        return flow

    rlt_img_list = [_augment(img) for img in img_list]
    rlt_flow_list = [_augment_flow(flow) for flow in flow_list]

    return rlt_img_list, rlt_flow_list


def channel_convert(in_c, tar_type, img_list):
    """conversion among BGR, gray and y"""
    if in_c == 3 and tar_type == 'gray':  # BGR to gray
        gray_list = [cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) for img in img_list]
        return [np.expand_dims(img, axis=2) for img in gray_list]
    elif in_c == 3 and tar_type == 'y':  # BGR to y
        y_list = [bgr2ycbcr(img, only_y=True) for img in img_list]
        return [np.expand_dims(img, axis=2) for img in y_list]
    elif in_c == 1 and tar_type == 'RGB':  # gray/y to BGR
        return [cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) for img in img_list]
    else:
        return img_list


def rgb2ycbcr(img, only_y=True):
    """same as matlab rgb2ycbcr
    only_y: only return Y channel
    Input:
        uint8, [0, 255]
        float, [0, 1]
    """
    in_img_type = img.dtype
    img.astype(np.float32)
    if in_img_type != np.uint8:
        img *= 255.
    # convert
    if only_y:
        rlt = np.dot(img, [65.481, 128.553, 24.966]) / 255.0 + 16.0
    else:
        rlt = np.matmul(img, [[65.481, -37.797, 112.0], [128.553, -74.203, -93.786],
                              [24.966, 112.0, -18.214]]) / 255.0 + [16, 128, 128]
    if in_img_type == np.uint8:
        rlt = rlt.round()
    else:
        rlt /= 255.
    return rlt.astype(in_img_type)


def bgr2ycbcr(img, only_y=True):
    """bgr version of rgb2ycbcr
    only_y: only return Y channel
    Input:
        uint8, [0, 255]
        float, [0, 1]
    """
    in_img_type = img.dtype
    img.astype(np.float32)
    if in_img_type != np.uint8:
        img *= 255.
    # convert
    if only_y:
        rlt = np.dot(img, [24.966, 128.553, 65.481]) / 255.0 + 16.0
    else:
        rlt = np.matmul(img, [[24.966, 112.0, -18.214], [128.553, -74.203, -93.786],
                              [65.481, -37.797, 112.0]]) / 255.0 + [16, 128, 128]
    if in_img_type == np.uint8:
        rlt = rlt.round()
    else:
        rlt /= 255.
    return rlt.astype(in_img_type)


def ycbcr2rgb(img):
    """same as matlab ycbcr2rgb
    Input:
        uint8, [0, 255]
        float, [0, 1]
    """
    in_img_type = img.dtype
    img.astype(np.float32)
    if in_img_type != np.uint8:
        img *= 255.
    # convert
    rlt = np.matmul(img, [[0.00456621, 0.00456621, 0.00456621], [0, -0.00153632, 0.00791071],
                          [0.00625893, -0.00318811, 0]]) * 255.0 + [-222.921, 135.576, -276.836]
    if in_img_type == np.uint8:
        rlt = rlt.round()
    else:
        rlt /= 255.
    return rlt.astype(in_img_type)


def modcrop(img_in, scale):
    """img_in: Numpy, HWC or HW"""
    img = np.copy(img_in)
    if img.ndim == 2:
        H, W = img.shape
        H_r, W_r = H % scale, W % scale
        img = img[:H - H_r, :W - W_r]
    elif img.ndim == 3:
        H, W, C = img.shape
        H_r, W_r = H % scale, W % scale
        img = img[:H - H_r, :W - W_r, :]
    else:
        raise ValueError('Wrong img ndim: [{:d}].'.format(img.ndim))
    return img


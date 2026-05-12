import os
import cv2
import numpy as np
import jittor as jt
from jittor.dataset import Dataset
import albumentations as A

def read_color_array(path: str):
    """读取彩色图像并转为 RGB 格式"""
    bgr_array = cv2.imread(path, cv2.IMREAD_COLOR)
    assert bgr_array is not None, f"Image Not Found: {path}"
    rgb_array = cv2.cvtColor(bgr_array, cv2.COLOR_BGR2RGB)
    return rgb_array

def read_gray_array(path: str, thr=-1):
    """读取灰度图（Mask）并可选择进行二值化"""
    gray_array = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    assert gray_array is not None, f"Image Not Found: {path}"
    if thr >= 0:
        gray_array = gray_array > thr
    return gray_array.astype(np.float32)

def resize(image, height, width):
    """标准的双线性插值缩放"""
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)

def ms_resize(image, scales, base_h, base_w):
    """多尺度缩放函数，替代原版 ops.ms_resize"""
    images = []
    for scale in scales:
        h, w = int(base_h * scale), int(base_w * scale)
        images.append(resize(image, height=h, width=w))
    return images

# ==========================================
# Jittor 版训练数据集
# ==========================================
class ImageTrainDataset(Dataset):
    def __init__(self, dataset_infos: dict, shape: dict, batch_size=4, num_workers=2, shuffle=False):
        super().__init__()
        self.shape = shape
        self.total_data_paths = []
        
        # 解析路径 (和原来完全一致)
        for dataset_name, dataset_info in dataset_infos.items():
            image_path = os.path.join(dataset_info["root"], dataset_info["image"]["path"])
            image_suffix = dataset_info["image"]["suffix"]
            mask_path = os.path.join(dataset_info["root"], dataset_info["mask"]["path"])
            mask_suffix = dataset_info["mask"]["suffix"]

            image_names = [p[: -len(image_suffix)] for p in sorted(os.listdir(image_path)) if p.endswith(image_suffix)]
            mask_names = [p[: -len(mask_suffix)] for p in sorted(os.listdir(mask_path)) if p.endswith(mask_suffix)]
            valid_names = sorted(set(image_names).intersection(mask_names))
            data_paths = [
                (os.path.join(image_path, n) + image_suffix, os.path.join(mask_path, n) + mask_suffix)
                for n in valid_names
            ]
            self.total_data_paths.extend(data_paths)

        # 数据增强 (和原来完全一致)
        # self.trains = A.Compose([
        #     A.HorizontalFlip(p=0.5),
        #     A.Rotate(limit=90, p=0.5, interpolation=cv2.INTER_LINEAR, border_mode=cv2.BORDER_REPLICATE),
        #     A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.5),
        #     A.HueSaturationValue(hue_shift_limit=5, sat_shift_limit=10, val_shift_limit=10, p=0.5),
        # ])

        # 【Jittor 核心区别】必须使用 set_attrs 配置批处理和多线程参数
        self.set_attrs(
            batch_size=batch_size, 
            total_len=len(self.total_data_paths), 
            shuffle=shuffle,
            num_workers=num_workers
        )

    def __getitem__(self, index):
        image_path, mask_path = self.total_data_paths[index]
        image = read_color_array(image_path)
        mask = read_gray_array(mask_path, thr=0)
        
        if image.shape[:2] != mask.shape:
            h, w = mask.shape
            image = resize(image, height=h, width=w)

        # 应用数据增强
        # transformed = self.trains(image=image, mask=mask)
        # image = transformed["image"]
        # mask = transformed["mask"]

        base_h = self.shape["h"]
        base_w = self.shape["w"]

        # 多尺度处理
        images = ms_resize(image, scales=(0.5, 1.0, 1.5), base_h=base_h, base_w=base_w)
        
        # 转为 Numpy 格式，取代 torch 的 permute 和 div
        # HWC -> CHW, 归一化到 0-1
        image_s = np.transpose(images[0], (2, 0, 1)).astype(np.float32) / 255.0
        image_m = np.transpose(images[1], (2, 0, 1)).astype(np.float32) / 255.0
        image_l = np.transpose(images[2], (2, 0, 1)).astype(np.float32) / 255.0

        mask = resize(mask, height=base_h, width=base_w)
        # 添加通道维度 [H, W] -> [1, H, W]
        mask = np.expand_dims(mask, axis=0).astype(np.float32)

        # 返回纯字典，Jittor DataLoader 会自动进行 batch 组装并转换为 jt.Var
        return dict(
            data={
                "image_s": image_s,
                "image_m": image_m,
                "image_l": image_l,
                "mask": mask,
            }
        )

# ==========================================
# Jittor 版测试数据集
# ==========================================
class ImageTestDataset(Dataset):
    def __init__(self, dataset_info: dict, shape: dict, batch_size=1, num_workers=2):
        super().__init__()
        self.shape = shape

        image_path = os.path.join(dataset_info["root"], dataset_info["image"]["path"])
        image_suffix = dataset_info["image"]["suffix"]
        mask_path = os.path.join(dataset_info["root"], dataset_info["mask"]["path"])
        mask_suffix = dataset_info["mask"]["suffix"]

        image_names = [p[: -len(image_suffix)] for p in sorted(os.listdir(image_path)) if p.endswith(image_suffix)]
        mask_names = [p[: -len(mask_suffix)] for p in sorted(os.listdir(mask_path)) if p.endswith(mask_suffix)]
        valid_names = sorted(set(image_names).intersection(mask_names))
        self.total_data_paths = [
            (os.path.join(image_path, n) + image_suffix, os.path.join(mask_path, n) + mask_suffix) for n in valid_names
        ]

        # 测试集通常 shuffle=False
        self.set_attrs(
            batch_size=batch_size, 
            total_len=len(self.total_data_paths), 
            shuffle=False,
            num_workers=num_workers
        )

    def __getitem__(self, index):
        image_path, mask_path = self.total_data_paths[index]
        image = read_color_array(image_path)

        base_h = self.shape["h"]
        base_w = self.shape["w"]

        images = ms_resize(image, scales=(0.5, 1.0, 1.5), base_h=base_h, base_w=base_w)
        
        image_s = np.transpose(images[0], (2, 0, 1)).astype(np.float32) / 255.0
        image_m = np.transpose(images[1], (2, 0, 1)).astype(np.float32) / 255.0
        image_l = np.transpose(images[2], (2, 0, 1)).astype(np.float32) / 255.0

        return dict(
            data={"image_s": image_s, "image_m": image_m, "image_l": image_l},
            info=dict(mask_path=mask_path, group_name="image"),
        )
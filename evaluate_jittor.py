import os
import cv2
import time
import numpy as np
import jittor as jt
from tqdm import tqdm

# ==========================================
# 导入你的模型和底层处理函数
# ==========================================
from jittor_methods.zoomnext import RN50_ZoomNeXt
# 假设你之前写的数据读取工具函数在这个文件里
# 如果在其他地方，请自行修改导入路径
from utils.io import read_color_array 
from utils.ops import ms_resize, resize 

# ==========================================
# 1. Jittor 版测试数据集
# ==========================================
class ImageTestDataset(jt.dataset.Dataset):
    def __init__(self, dataset_info: dict, shape: dict):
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

        # 测试集通常 batch_size 设为 1，不打乱顺序
        self.set_attrs(batch_size=1, total_len=len(self.total_data_paths), shuffle=False, num_workers=2)

    def __getitem__(self, index):
        image_path, mask_path = self.total_data_paths[index]
        image = read_color_array(image_path)

        base_h = self.shape["h"]
        base_w = self.shape["w"]

        # 多尺度缩放 (与训练集对齐)
        images = ms_resize(image, scales=(0.5, 1.0, 1.5), base_h=base_h, base_w=base_w)
        
        # HWC -> CHW 并归一化到 0~1
        image_s = np.transpose(images[0], (2, 0, 1)).astype(np.float32) / 255.0
        image_m = np.transpose(images[1], (2, 0, 1)).astype(np.float32) / 255.0
        image_l = np.transpose(images[2], (2, 0, 1)).astype(np.float32) / 255.0

        return dict(
            data={"image_s": image_s, "image_m": image_m, "image_l": image_l},
            info={"mask_path": mask_path, "group_name": "image"}
        )

# ==========================================
# 2. 核心评估流程
# ==========================================
def evaluate(model, test_loader, save_dir):
    model.eval()
    os.makedirs(save_dir, exist_ok=True)
    
    # 用来计算最基础的 MAE 以供实时参考
    mae_sum = 0.0
    total_imgs = 0

    print(f"🚀 开始测试，预测结果将保存在: {save_dir}")
    
    # jt.no_grad() 是推理阶段省显存和加速的关键！
    with jt.no_grad():
        for batch in tqdm(test_loader, desc="[EVAL]"):
            data_dict = batch["data"]
            mask_paths = batch["info"]["mask_path"]
            
            # 1. 前向推理
            logits = model(data_dict)
            
            # 2. 计算概率并转为 numpy 数组 (提取数值)
            probs = jt.sigmoid(logits).squeeze(1).numpy() # Shape: (B, H, W)
            
            # 3. 逐张图片后处理
            for i in range(len(probs)):
                pred = probs[i]
                mask_path = mask_paths[i]
                
                # 读取原图尺寸的 GT
                mask_array = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                if mask_array is None:
                    continue
                mask_h, mask_w = mask_array.shape
                
                # 按照 PyTorch 原版的逻辑：Min-Max 归一化
                pred = pred - pred.min()
                pred = pred / (pred.max() + 1e-8)
                
                # Resize 回到原始 Ground Truth 的尺寸
                pred_resized = resize(pred, height=mask_h, width=mask_w)
                
                # 还原为 0-255 的图片保存
                pred_img = (pred_resized * 255).astype(np.uint8)
                save_name = os.path.basename(mask_path)
                
                # 兼容 png / jpg 后缀替换
                save_name = save_name.replace(".jpg", ".png") 
                cv2.imwrite(os.path.join(save_dir, save_name), pred_img)
                
                # 顺手算一个实时的 MAE 
                gt_normalized = mask_array.astype(np.float32) / 255.0
                mae = np.mean(np.abs(pred_resized - gt_normalized))
                mae_sum += mae
                total_imgs += 1

    final_mae = mae_sum / total_imgs if total_imgs > 0 else 0
    print(f"✅ 测试完成！实时粗略 MAE: {final_mae:.4f}")
    return final_mae

# ==========================================
# 3. 主函数
# ==========================================
def main():
    # ⚠️ 替换为你的测试集路径
    dataset_info = {
        "COD10K_Test": {
            "root": "/hy-tmp/ZoomNeXt/mini_data/test", 
            "image": {"path": "Image", "suffix": ".jpg"},
            "mask": {"path": "GT", "suffix": ".png"}
        }
    }
    
    test_name = "COD10K_Test"
    
    print("=> 加载测试数据集...")
    test_dataset = ImageTestDataset(
        dataset_info=dataset_info[test_name], 
        shape={"h": 384, "w": 384}
    )

    print("=> 初始化模型并加载权重...")
    model = RN50_ZoomNeXt()
    
    # ⚠️ 替换为你训练好的那个最新 Epoch 的 Jittor 权重
    weight_path = "./outputs/weights/zoomnext_epoch_50.pkl" 
    model.load(weight_path)
    print(f"🚀 成功加载权重: {weight_path}")

    save_dir = os.path.join("./outputs/predictions", test_name)
    
    # 执行评估
    evaluate(model, test_dataset, save_dir)

if __name__ == "__main__":
    main()
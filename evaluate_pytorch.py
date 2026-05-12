import os
import cv2
import time
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# ==========================================
# 导入你的模型和底层处理函数
# ==========================================
import methods as model_zoo
# 假设你的读取工具函数在 utils.io 和 utils.ops 里
from utils.io import read_color_array 
from utils.ops import ms_resize, resize 

# ==========================================
# 1. PyTorch 版测试数据集
# ==========================================
class ImageTestDataset(Dataset):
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

    def __len__(self):
        return len(self.total_data_paths)

    def __getitem__(self, index):
        image_path, mask_path = self.total_data_paths[index]
        image = read_color_array(image_path)

        base_h = self.shape["h"]
        base_w = self.shape["w"]

        # 多尺度缩放
        images = ms_resize(image, scales=(0.5, 1.0, 1.5), base_h=base_h, base_w=base_w)
        
        # 【PyTorch 特有】：使用 from_numpy + div(255) + permute
        image_s = torch.from_numpy(images[0]).float().div(255.0).permute(2, 0, 1)
        image_m = torch.from_numpy(images[1]).float().div(255.0).permute(2, 0, 1)
        image_l = torch.from_numpy(images[2]).float().div(255.0).permute(2, 0, 1)

        return dict(
            data={"image_s": image_s, "image_m": image_m, "image_l": image_l},
            info={"mask_path": mask_path, "group_name": "image"}
        )

# ==========================================
# 工具函数：将数据字典推送到 GPU
# ==========================================
def to_device(data, device):
    if isinstance(data, torch.Tensor):
        return data.to(device)
    elif isinstance(data, dict):
        return {k: to_device(v, device) for k, v in data.items()}
    elif isinstance(data, list):
        return [to_device(v, device) for v in data]
    return data

# ==========================================
# 2. 核心评估流程
# ==========================================
def evaluate(model, test_loader, device, save_dir):
    model.eval()
    os.makedirs(save_dir, exist_ok=True)
    
    mae_sum = 0.0
    total_imgs = 0

    print(f"🚀 开始测试，预测结果将保存在: {save_dir}")
    
    # 【PyTorch 特有】：切断计算图
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="[EVAL]"):
            # 将输入数据移至 GPU
            data_dict = to_device(batch["data"], device)
            mask_paths = batch["info"]["mask_path"]  # DataLoader 默认会把 string 打包成 tuple/list
            
            # 1. 前向推理 (注意：eval 模式下应该只返回 logits)
            logits = model(data=data_dict)
            
            # 2. 【PyTorch 特有】：计算概率，切回 CPU，并转为 numpy
            probs = logits.sigmoid().squeeze(1).cpu().numpy() # Shape: (B, H, W)
            
            # 3. 逐张图片后处理
            for i in range(len(probs)):
                pred = probs[i]
                mask_path = mask_paths[i]
                
                mask_array = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                if mask_array is None:
                    continue
                mask_h, mask_w = mask_array.shape
                
                # Min-Max 归一化以增强显著性对比度
                pred = pred - pred.min()
                pred = pred / (pred.max() + 1e-8)
                
                # Resize 回到原始 Ground Truth 的尺寸
                pred_resized = resize(pred, height=mask_h, width=mask_w)
                
                # 还原为 0-255 的图片保存
                pred_img = (pred_resized * 255).astype(np.uint8)
                save_name = os.path.basename(mask_path)
                
                save_name = save_name.replace(".jpg", ".png") 
                cv2.imwrite(os.path.join(save_dir, save_name), pred_img)
                
                # 实时计算粗略 MAE 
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
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"=> 当前测试设备: {device}")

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
    
    # 【PyTorch 特有】：使用 DataLoader 封装
    test_loader = DataLoader(
        dataset=test_dataset, 
        batch_size=1, 
        shuffle=False, 
        num_workers=2, 
        pin_memory=True
    )

    print("=> 初始化模型...")
    # 通过你原本的代码逻辑获取模型实例
    model_class = model_zoo.__dict__.get("RN50_ZoomNeXt")
    model = model_class(num_frames=1, pretrained=False, use_checkpoint=False)
    
    # ⚠️ 替换为你训练好的 PyTorch 权重路径
    weight_path = "./outputs/pytorch_ref/RN50_ZoomNeXt_BS4_LR0.0001_E150_H384_W384_OPMadam_OPGMfinetune_SCstep_AMP/exp_1/pth/state_final.pth" 
    
    # 加载权重并移至显卡
    state_dict = torch.load(weight_path, map_location="cpu")
    print("Checkpoint 里的 keys:", state_dict.keys()) # 🌟 看看都有哪些 key！
    # 如果是用 mmengine 或自定义 io 保存的，可能需要取 state_dict["model"] 等
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    
    print(f"🚀 成功加载权重: {weight_path}")

    save_dir = os.path.join("./outputs/predictions_pytorch", test_name)
    
    # 执行评估
    evaluate(model, test_loader, device, save_dir)

if __name__ == "__main__":
    main()
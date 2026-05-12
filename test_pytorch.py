import os
import cv2
import numpy as np
import torch
from tqdm import tqdm

# ==========================================
# ⚠️ 导入你原版的 PyTorch 模型
# 根据你原版代码的结构，可能是类似下面的导入方式：
from methods.zoomnext.zoomnext import RN50_ZoomNeXt 
# ==========================================

def main():
    # 1. 路径配置
    # test_img_dir = "./mini_data/test/Image"
    test_img_dir = "/hy-tmp/CAMO/Imgs"
    save_dir = "./outputs/predictions_pytorch/COD10K_Test_all"
    weight_path = "./outputs/pytorch_ref/RN50_ZoomNeXt_BS4_LR0.0001_E50_H384_W384_OPMadam_OPGMfinetune_SCstep_AMP/exp_3/pth/state_final.pth" 

    os.makedirs(save_dir, exist_ok=True)

    print(f"=> 加载 PyTorch 模型和权重: {weight_path}")
    # ⚠️ 请确保模型名称和参数与你训练时一致
    model = RN50_ZoomNeXt().cuda()
    
    # 兼容加载字典或模型本体
    checkpoint = torch.load(weight_path, map_location="cuda")
    if 'state_dict' in checkpoint:
        model.load_state_dict(checkpoint['state_dict'])
    else:
        model.load_state_dict(checkpoint)
        
    model.eval()

    # ==========================================
    # 🌟 核心修复 1：严格对齐原版 Dataset
    # 缩放逻辑 (0.5, 1.0, 1.5)，且只除以 255！
    # ==========================================
    def preprocess(image, scale, base_size=384):
        h, w = int(base_size * scale), int(base_size * scale)
        img_resized = cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)
        # 只除以 255.0，绝对不能减去均值！因为模型内部的 normalizer 会做这件事
        img_resized = img_resized.astype(np.float32) / 255.0 
        tensor = torch.tensor(img_resized.transpose(2, 0, 1)).unsqueeze(0).cuda()
        return tensor

    img_names = [f for f in os.listdir(test_img_dir) if f.endswith(('.jpg', '.png'))]
    print(f"=> 开始对 {len(img_names)} 张测试图片进行 PyTorch 推理...")

    for img_name in tqdm(img_names, desc="[PyTorch Inference]"):
        img_path = os.path.join(test_img_dir, img_name)
        
        # 读取并转为 RGB
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        original_h, original_w = img.shape[:2]

        # 严格对应原版的 (0.5, 1.0, 1.5) 尺度金字塔
        img_s = preprocess(img, 0.5) # 192x192
        img_m = preprocess(img, 1.0) # 384x384
        img_l = preprocess(img, 1.5) # 576x576
        
        dummy_mask = torch.zeros((1, 1, 384, 384)).cuda()

        data_dict = {
            "image_s": img_s,
            "image_m": img_m,
            "image_l": img_l,
            "mask": dummy_mask
        }

        with torch.no_grad():
            # 兼容原版的 kwargs 传参
            logits = model(data=data_dict)
            
            # Sigmoid 激活并放到 CPU
            pred = torch.sigmoid(logits).squeeze().cpu().numpy()
            
            # ==========================================
            # 🌟 核心修复 2：完美还原 Evaluator.eval 的后处理
            # 这一步保证了评估指标计算时的数值分布绝对一致
            # ==========================================
            pred = pred - pred.min()
            pred = pred / (pred.max() + 1e-8)
            
            # 缩放回原图的分辨率并转为图像格式
            pred = cv2.resize(pred, (original_w, original_h), interpolation=cv2.INTER_LINEAR)
            pred = (pred * 255).astype(np.uint8)
            
            save_name = img_name.replace('.jpg', '.png')
            save_path = os.path.join(save_dir, save_name)
            cv2.imwrite(save_path, pred)

    print(f"\n✅ PyTorch 预测图已完美保存至: {save_dir}")

if __name__ == "__main__":
    main()
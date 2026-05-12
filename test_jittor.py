import os

# 必须在 import cv2 和 import jittor 之前！
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import cv2
import numpy as np
import jittor as jt
from tqdm import tqdm

from jittor_methods.zoomnext import RN50_ZoomNeXt

jt.flags.use_cuda = 1

def main():
    test_dataset_infos = {
        "COD10K": { 
            "root": "/hy-tmp/COD-TestDataset/COD10K", 
            "image": {"path": "Imgs", "suffix": ".jpg"},
            "mask": {"path": "GT", "suffix": ".png"}
        },
        "NC4K": { 
            "root": "/hy-tmp/COD-TestDataset/NC4K", 
            "image": {"path": "Imgs", "suffix": ".jpg"},
            "mask": {"path": "GT", "suffix": ".png"}
        },
        # CAMO 和 CHAMELEON 同理...
    }
    
    # test_img_dir = "./mini_data/test/Image"
    test_img_dir = "/hy-tmp/CAMO/Imgs"
    save_dir = "./outputs/predictions/COD10K_Test_all"
    weight_path = "./outputs/weights/zoomnext_epoch_50.pkl" 

    os.makedirs(save_dir, exist_ok=True)

    print(f"=> 加载 Jittor 模型和权重: {weight_path}")
    model = RN50_ZoomNeXt()
    model.load(weight_path)
    model.eval()

    # ==========================================
    # 🌟 修复 1：严格对齐原版 Dataset 的缩放逻辑 (0.5, 1.0, 1.5)
    # 🌟 修复 2：绝对禁止在此处减去均值！只除以 255.0！
    # ==========================================
    def preprocess(image, scale, base_size=384):
        h, w = int(base_size * scale), int(base_size * scale)
        img_resized = cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)
        # 只除以 255，不减 mean 不除 std！
        img_resized = img_resized.astype(np.float32) / 255.0 
        return jt.array(img_resized.transpose(2, 0, 1)).unsqueeze(0)

    img_names = [f for f in os.listdir(test_img_dir) if f.endswith(('.jpg', '.png'))]
    print(f"=> 开始推理...")

    for img_name in tqdm(img_names, desc="[Jittor Inference]"):
        img_path = os.path.join(test_img_dir, img_name)
        
        # ⚠️ 注意：你的原版用 io.read_color_array 读取，通常是 RGB
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        original_h, original_w = img.shape[:2]

        # 严格对应原版的 (0.5, 1.0, 1.5)
        img_s = preprocess(img, 0.5) # 192x192
        img_m = preprocess(img, 1.0) # 384x384
        img_l = preprocess(img, 1.5) # 576x576
        
        # Dummy mask 需与 image_m (1.0 尺度) 尺寸一致
        dummy_mask = jt.zeros((1, 1, 384, 384))

        data_dict = {
            "image_s": img_s,
            "image_m": img_m,
            "image_l": img_l,
            "mask": dummy_mask
        }

        with jt.no_grad():
            logits = model(data_dict)
            
            # 取 Sigmoid，去掉 Batch 维度
            pred = jt.sigmoid(logits).squeeze().numpy()
            
            # ==========================================
            # 🌟 修复 3：完美还原 Evaluator.eval 中的 Min-Max 操作
            # ==========================================
            pred = pred - pred.min()
            pred = pred / (pred.max() + 1e-8)
            
            # 缩放回 mask_array 的尺寸并乘 255
            pred = cv2.resize(pred, (original_w, original_h), interpolation=cv2.INTER_LINEAR)
            pred = (pred * 255).astype(np.uint8)
            
            save_name = img_name.replace('.jpg', '.png')
            save_path = os.path.join(save_dir, save_name)
            cv2.imwrite(save_path, pred)

    print(f"\n✅ Jittor 预测图已完美保存至: {save_dir}")

if __name__ == "__main__":
    main()
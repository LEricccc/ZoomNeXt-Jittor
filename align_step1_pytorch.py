import torch
import numpy as np

# ⚠️ 注意：这里导入的是你【原版 PyTorch】的模型
from methods.zoomnext.zoomnext import RN50_ZoomNeXt # 替换为实际的原版模型导入路径

def main():
    print("=> 初始化 PyTorch 模型...")
    model = RN50_ZoomNeXt()
    
    # 【关键】切换到 eval 模式，关闭 Dropout 随机丢弃，固定 BatchNorm
    model.eval() 
    
    # 保存当前的随机初始化权重为基准权重
    weight_path = "align_weights.pth"
    torch.save(model.state_dict(), weight_path)
    print(f"=> 基准权重已保存至: {weight_path}")

    # 【关键】构造绝对相同的假数据：全 1 矩阵
    # ZoomNeXt 需要三个尺度的输入
    dummy_data = {
        "image_s": torch.ones(2, 3, 128, 128),
        "image_m": torch.ones(2, 3, 256, 256),
        "image_l": torch.ones(2, 3, 384, 384)
    }

    print("=> 正在进行前向传播...")
    with torch.no_grad():
        out = model(dummy_data)
    
    # 提取输出特征的统计量作为“标准答案”
    out_sum = out.sum().item()
    out_mean = out.mean().item()
    
    print("\n====== 🌟 PyTorch 标准答案 🌟 ======")
    print(f"输出特征求和 (Sum)  : {out_sum:.6f}")
    print(f"输出特征平均 (Mean) : {out_mean:.6f}")
    print("===================================\n")

if __name__ == "__main__":
    main()
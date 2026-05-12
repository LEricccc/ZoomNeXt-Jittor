import jittor as jt
import numpy as np

# ⚠️ 注意：这里导入的是你【修改后的 Jittor】模型
from jittor_methods.zoomnext import RN50_ZoomNeXt

jt.flags.use_cuda = 1

def main():
    print("=> 初始化 Jittor 模型...")
    model = RN50_ZoomNeXt()
    
    # 【关键】切换到 eval 模式
    model.eval()
    
    # 【关键】Jittor 原生支持直接加载 PyTorch 的 .pth 字典！
    weight_path = "align_weights.pth"
    model.load(weight_path)
    print(f"=> 成功加载 PyTorch 基准权重: {weight_path}")

    # 构造与 PyTorch 绝对相同的全 1 矩阵
    dummy_data = {
        "image_s": jt.ones((2, 3, 128, 128)),
        "image_m": jt.ones((2, 3, 256, 256)),
        "image_l": jt.ones((2, 3, 384, 384))
    }

    print("=> 正在进行前向传播...")
    # Jittor 中不需要写 no_grad，默认不调用 backward 就不会建反向图
    out = model(dummy_data)
    
    # 同步并提取统计量
    jt.sync_all(True)
    out_sum = out.sum().item()
    out_mean = out.mean().item()
    
    print("\n====== 🌟 Jittor 考试交卷 🌟 ======")
    print(f"输出特征求和 (Sum)  : {out_sum:.6f}")
    print(f"输出特征平均 (Mean) : {out_mean:.6f}")
    print("===================================\n")

if __name__ == "__main__":
    main()
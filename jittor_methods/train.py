import jittor as jt
from jittor import nn
import numpy as np
import time

# 导入你之前写的模块
from dataset import ImageTrainDataset # 假设你的 dataset 存在 dataset.py 里
from zoomnext import RN50_ZoomNeXt    # 假设模型在 zoomnext.py 里

# 开启 Jittor 全局混合精度训练 (AMP) 与 GPU 支持
jt.flags.use_cuda = 1
jt.flags.use_amp = 1 

# ==========================================
# 1. 损失函数：Jittor 版 UAL + BCE Loss
# ==========================================
def get_ual_coef(curr_iter, total_iters):
    """计算余弦上升的 UAL 权重系数"""
    perc = curr_iter / total_iters
    normalized_coef = (1 - np.cos(perc * np.pi)) / 2
    return float(normalized_coef)

def compute_loss(logits, mask, ual_coef):
    """
    logits: 模型输出未激活的值 [B, 1, H, W]
    mask: 真实标签 [B, 1, H, W]
    """
    # 1. 基础 BCE Loss
    bce_loss = nn.bce_loss_with_logits(logits, mask)
    
    # 2. UAL Loss
    prob = jt.sigmoid(logits)
    # Jittor 数学运算完美对应：1 - (abs(2p - 1) ** 2)
    ual_loss = ual_coef * (1 - jt.pow(jt.abs(2 * prob - 1), 2)).mean()
    
    return bce_loss + ual_loss, bce_loss, ual_loss

# ==========================================
# 2. 模型与参数分组配置
# ==========================================
def main():
    print("初始化模型与数据集...")
    model = RN50_ZoomNeXt()
    
    # 加载预训练权重 (骨干网络)
    # 这里应该加载你下载的初始参数（而不是最终训练好的完整参数）
    jt.load_parameters(model.encoder, "weights/resnet50-timm.pth")
    
    # 按照原作者逻辑：区分骨干网络和新模块的学习率
    pretrained_params = []
    retrained_params = []
    
    for name, param in model.named_parameters():
        if name.startswith("encoder."):
            pretrained_params.append(param)
        else:
            retrained_params.append(param)
            
    # 设置基础超参数 (参考你的 cfg)
    base_lr = 0.0001
    batch_size = 4
    num_epochs = 150
    
    # 优化器配置：骨干网络学习率打一折 (diff_factor=0.1)
    optimizer = jt.optim.AdamW([
        {'params': pretrained_params, 'lr': base_lr * 0.1},
        {'params': retrained_params, 'lr': base_lr}
    ], weight_decay=0)
    
    # 初始化数据集
    print("正在加载数据集...")
    
    # 1. 将你的 YAML 配置手写成 Python 字典
    # 注意：这里只放训练集 (COD10K_Train)，测试集先不管
    dataset_infos = {
        "COD10K_Train": {
            "root": "./mini_data/train",
            "image": {
                "path": "Image",
                "suffix": ".jpg"
            },
            "mask": {
                "path": "GT",
                "suffix": ".png"
            }
        }
    }
    train_dataset = ImageTrainDataset(
        dataset_infos=dataset_infos, 
        shape={"h": 384, "w": 384}, 
        batch_size=batch_size,
        num_workers=2,      # 开启 2 个后台进程加载数据加速
        shuffle=True        # 训练时打乱顺序
    )
    
    # 迭代步数计算
    iters_per_epoch = len(train_dataset)
    total_iters = iters_per_epoch * num_epochs
    curr_iter = 0
    
    print(f"✅ 数据集加载成功！共 {iters_per_epoch * batch_size} 张图片。")
    print(f"✅ 预计每个 Epoch 迭代 {iters_per_epoch} 步，总共 {total_iters} 步。")
    
    # ====== 冻结 BN 层 (核心技巧) ======
    print("冻结 Backbone 的 BatchNorm 层...")
    for name, module in model.encoder.named_modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()
            module.weight.stop_grad()
            module.bias.stop_grad()

    # ==========================================
    # 3. 训练主循环
    # ==========================================
    for epoch in range(num_epochs):
        model.train()
        
        # 每次 epoch 开始前，再次确保 BN 是冻结的
        for name, module in model.encoder.named_modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
                
        for batch_idx, batch in enumerate(train_dataset):
            data_dict = batch["data"]
            mask_gt = data_dict["mask"]
            
            # 动态计算 UAL 系数
            ual_coef = get_ual_coef(curr_iter, total_iters)
            
            # 前向传播
            logits = model(data_dict)
            
            # 计算损失
            loss, bce, ual = compute_loss(logits, mask_gt, ual_coef)
            
            # 优化参数
            optimizer.step(loss)
            
            curr_iter += 1
            
            if batch_idx % 20 == 0:
                print(f"Epoch [{epoch}/{num_epochs}] Iter [{batch_idx}/{len(train_dataset)}] "
                      f"Loss: {loss.item():.4f} (BCE: {bce.item():.4f}, UAL: {ual.item():.4f})")

if __name__ == "__main__":
    main()
import os
import sys
import argparse

# ==============================================================================
# 🛡️ 第一道防线：核弹级底层线程锁 (绝对禁止移动到下方！)
# 解决 Albumentations / Jittor 多进程 fork 时的 Segfault (Invalid Pointer)
# ==============================================================================
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import cv2
cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)

# ==============================================================================
# 📦 标准库与第三方库导入
# ==============================================================================
import gc
import time
import numpy as np
import jittor as jt
from jittor import nn
from tensorboardX import SummaryWriter
import random

# 导入你的核心模块
from jittor_methods.zoomnext import RN50_ZoomNeXt
from jittor_methods.dataset import ImageTrainDataset 

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    jt.set_global_seed(seed) # PyTorch 端写 torch.manual_seed(seed) 及 torch.cuda.manual_seed_all(seed)

seed_everything(42)

# ==============================================================================
# ⚙️ 框架全局设置
# ==============================================================================
jt.flags.use_cuda = 1
# 开启混合精度训练 (AMP) 提升 A100 的吞吐量并节省显存
jt.flags.auto_mixed_precision_level = 1 

# ==============================================================================
# 🛠️ 工具类与辅助函数
# ==============================================================================
class Logger(object):
    def __init__(self, filename="log_jittor.txt"):
        self.terminal = sys.stdout
        self.log = open(filename, "w", encoding="utf-8")
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()
    def flush(self):
        pass
sys.stdout = Logger("log_jittor.txt")


class AverageMeter:
    """计算并存储平均值和当前值的记录器"""
    def __init__(self):
        self.reset()
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

def get_ual_coef(curr_iter, total_iters):
    """计算 UAL 损失的动态系数 (Cosine Annealing)"""
    perc = curr_iter / total_iters
    return float((1 - np.cos(perc * np.pi)) / 2)

# ==============================================================================
# 🧪 核心计算隔离舱 (绝对防止张量逃逸与内存泄漏)
# ==============================================================================
def train_one_step(model, optimizer, batch, curr_iter, total_iters, grad_acc_steps=1):
    data_dict = batch["data"]
    mask_gt = data_dict["mask"]
    
    # 1. 彻底切断源头梯度追踪
    for k in data_dict.keys():
        data_dict[k] = data_dict[k].stop_grad()
    mask_gt = mask_gt.stop_grad()

    # 2. 前向传播
    logits = model(data_dict)
    
    # 3. 损失计算
    bce_loss = nn.binary_cross_entropy_with_logits(logits, mask_gt)
    prob = jt.sigmoid(logits)
    ual_coef_var = jt.array([get_ual_coef(curr_iter, total_iters)]).float32().stop_grad() 
    ual_loss = ual_coef_var * (1 - jt.pow(jt.abs(2 * prob - 1), 2)).mean()
    
    loss = (bce_loss + ual_loss) / grad_acc_steps
    
    # 4. 反向传播与参数更新
    optimizer.step(loss)
    
    # 5. 强制物理清理：等待 GPU 完成计算并提取纯数值
    jt.sync_all(True)
    loss_val = loss.item() * grad_acc_steps
    
    # 🔪 大扫除：彻底销毁当前 Step 所有的计算图变量
    del data_dict, mask_gt, logits, bce_loss, prob, ual_coef_var, ual_loss, loss
    
    return loss_val

# ==============================================================================
# 🚀 主训练流程
# ==============================================================================
def main():
    # --- 1. 配置参数 (你可以用 argparse 替换这里) ---
    base_lr = 1e-4
    batch_size = 4
    num_workers = 2
    num_epochs = 50
    grad_acc_steps = 1
    model_name = 'RN50_ZoomNeXt'
    save_dir = "./outputs/weights"
    os.makedirs(save_dir, exist_ok=True)

    print("=> 准备数据集...")
    # ⚠️ 请确认或替换为你的真实配置 / 解析器
    dataset_infos = {
        "COD10K": { # 举例，替换为你的真实配置
            "root": "/hy-tmp/ZoomNeXt/mini_data/train",  
            "image": {"path": "Image", "suffix": ".jpg"},
            "mask": {"path": "GT", "suffix": ".png"}
        }
    }
    
    train_loader = ImageTrainDataset(
        dataset_infos=dataset_infos, 
        shape={"h": 384, "w": 384}, 
        batch_size=batch_size, 
        num_workers=num_workers, 
        shuffle=False
    )


    # 统一将 Jittor 的日志存放到特定的 tb_logs 目录下
    tb_log_dir = "./outputs/tb_logs/jittor_run"
    os.makedirs(tb_log_dir, exist_ok=True)
    tb_writer = SummaryWriter(log_dir=tb_log_dir)
    print(f"📈 TensorBoard 日志已开启，保存至: {tb_log_dir}")


    print(f"=> 初始化模型 {model_name}...")
    model = RN50_ZoomNeXt()
    
    # 1. 加载权重
    init_weight_path = "pytorch_init.pth"
    if os.path.exists(init_weight_path):
        model.load(init_weight_path)
    
    # ==========================================
    # 🌟 修复关键：必须在构建优化器【之前】彻底冻结 BN 层！
    # ==========================================
    for name, module in model.encoder.named_modules():
        if isinstance(module, nn.BatchNorm2d):
            # 将 stop_grad() 直接作用于参数本身，切断梯度追踪
            module.weight.stop_grad()
            module.bias.stop_grad()
            module.eval() # 顺便设为 eval 模式，固定均值和方差

    # 2. 提取需要训练的参数 (跳过已经被冻结的参数)
    diff_factor = 0.1
    encoder_params = []
    decoder_params = []
    
    for name, param in model.named_parameters():
        if param.is_stop_grad(): # 完美避开刚刚被冻结的 BN 层参数
            continue
        if "encoder" in name: 
            encoder_params.append(param)
        else:
            decoder_params.append(param)


    # 3. 构造分组优化器
    optim_params = [
        {"params": encoder_params, "lr": base_lr * diff_factor},
        {"params": decoder_params, "lr": base_lr}
    ]
    optimizer = jt.optim.Adam(optim_params, lr=base_lr, weight_decay=0.0)

    total_iters = len(train_loader) * num_epochs
    curr_iter = 0

    # 4. 在 Epoch 循环内部，只需对抗 model.train() 的影响即可 
    for epoch in range(num_epochs):
        model.train()
        loss_meter = AverageMeter()
        epoch_start_time = time.time()
        
        # 仅仅锁定 BN 层的状态 (不再碰 weight 和 bias)
        for name, module in model.encoder.named_modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
                
        # ... 后面的 batch 循环不变 ...
                
        # --- 3. Batch 循环 ---
        for batch_idx, batch in enumerate(train_loader):
            iter_start_time = time.time()
            
            # ==========================================
            # 🌟 针对配置文件的调度器对齐：Step 阶梯衰减
            # ==========================================
            milestone = int(total_iters * 2 / 3) # 在 2/3 处衰减
            gamma = 0.1
            
            # 判断当前迭代步数是否跨过了里程碑
            decay_factor = gamma if curr_iter >= milestone else 1.0
            
            # 分别更新两个参数组的学习率
            optimizer.param_groups[0]['lr'] = base_lr * diff_factor * decay_factor # Encoder
            optimizer.param_groups[1]['lr'] = base_lr * decay_factor               # Decoder
            
            current_lr = base_lr * decay_factor
            optimizer.lr = current_lr

            # 扔进隔离舱训练
            loss_val = train_one_step(
                model=model, 
                optimizer=optimizer, 
                batch=batch, 
                curr_iter=curr_iter, 
                total_iters=total_iters,
                grad_acc_steps=grad_acc_steps
            )
            
            loss_meter.update(loss_val, n=batch_size)
            
            # --- 4. 显存保卫战 ---
            del batch  # 斩断 DataLoader 的引用
            if batch_idx % 20 == 0:
                gc.collect()
                jt.gc()
                
            # --- 5. 日志打印 ---
            if batch_idx % 50 == 0 or batch_idx == len(train_loader) - 1:
                iter_time = time.time() - iter_start_time
                # mem_used = os.popen("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits").read().strip()
                mem_used_str = os.popen("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits").read().strip()
                mem_used = float(mem_used_str) if mem_used_str.isdigit() else 0.0

                print(f"Epoch: [{epoch:03d}/{num_epochs}] "
                      f"Iter: [{batch_idx:04d}/{len(train_loader)}] | "
                      f"Loss: {loss_meter.val:.4f} (Avg: {loss_meter.avg:.4f}) | "
                      f"LR: {current_lr:.2e} | Time: {iter_time:.2f}s | Mem: {mem_used} MB")
            
                # 🌟 核心：将这 4 个核心维度写入 TensorBoard
                tb_writer.add_scalar('Align_Loss/Total', loss_val, curr_iter)
                tb_writer.add_scalar('Align_LR/Decoder', current_lr, curr_iter)
                tb_writer.add_scalar('Align_System/Iter_Time_sec', iter_time, curr_iter)
                tb_writer.add_scalar('Align_System/GPU_Memory_MB', mem_used, curr_iter)
            
            curr_iter += 1

        tb_writer.close()
        # --- 6. Epoch 结束处理 ---
        epoch_time = time.time() - epoch_start_time
        print(f"✅ Epoch [{epoch:03d}] 完成! 耗时: {epoch_time/60:.2f} 分钟. 平均 Loss: {loss_meter.avg:.4f}")
        print("-" * 60)

        # 保存权重 (可以自己改策略，比如每 10 个 epoch 存一次，或者存 best)
        if (epoch + 1) % 10 == 0 or epoch == num_epochs - 1:
            save_path = os.path.join(save_dir, f"zoomnext_epoch_{epoch+1}.pkl")
            jt.save(model.state_dict(), save_path)
            print(f"💾 模型权重已保存至: {save_path}")

    print("🎉 训练全部结束！")

if __name__ == "__main__":
    main()
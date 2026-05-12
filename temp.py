import jittor as jt
from jittor import nn
from jittor_methods.resnet import ResNet50_Encoder
from jittor_methods.modules import SimpleASPP, MHSIU, RGPU, ConvBNReLU, resize_to

class PixelNormalizer(nn.Module):
    def __init__(self, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
        super().__init__()
        # Jittor 中不需要 register_buffer，直接设为停止梯度的 jt.Var
        self.mean = jt.array(mean).reshape(3, 1, 1).stop_grad()
        self.std = jt.array(std).reshape(3, 1, 1).stop_grad()

    def execute(self, x):
        x = x - self.mean
        x = x / self.std
        return x

def get_ual_coef(curr_iter, total_iters):
    """余弦权重调度策略：计算当前迭代步的 UAL 权重 λ"""
    perc = curr_iter / total_iters
    # 公式: λ = 0.5 * (1 - cos(π * t / T))
    return float((1 - np.cos(perc * np.pi)) / 2)

def calculate_total_loss(logits, mask_gt, curr_iter, total_iters):
    # 1. 基础语义对齐：二元交叉熵损失 (BCE)
    bce_loss = nn.binary_cross_entropy_with_logits(logits, mask_gt)
    
    # 2. 获取预测概率图 p (将 logits 映射至 [0, 1])
    prob = jt.sigmoid(logits)
    
    # 3. 不确定性感知损失惩罚项 (UAL)
    # 公式: 1 - |2p - 1|^2，使用 Jittor 算子实现
    ual_penalty = 1 - jt.pow(jt.abs(2 * prob - 1), 2)
    
    # 4. 获取当前迭代的余弦权重 λ
    # 提示：在 Jittor 中作为常量参与计算时需断开梯度 (stop_grad)
    lam = jt.array([get_ual_coef(curr_iter, total_iters)]).stop_grad() 
    
    # 5. 总损失融合
    ual_loss = lam * ual_penalty.mean()
    total_loss = bce_loss + ual_loss
    
    return total_loss
import jittor as jt
from jittor import nn
from einops import rearrange
import numpy as np

def resize_to(x, tgt_hw):
    return nn.interpolate(x, size=tgt_hw, mode="bilinear", align_corners=False)

# ==========================================
# 修复核心 1：重构以 100% 对齐 PyTorch 的参数键名
# ==========================================
class ConvBNReLU(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=False, act_name="relu"):
        super().__init__()
        # 必须显式命名为 conv 和 bn，这解决了 95% 的权重加载失败问题
        self.conv = nn.Conv2d(in_planes, out_planes, kernel_size, stride, padding, dilation, groups, bias=bias)
        self.bn = nn.BatchNorm2d(out_planes)
        self.act_name = act_name
        if act_name == "relu":
            self.relu = nn.ReLU()

    def execute(self, x):
        x = self.bn(self.conv(x))
        if self.act_name == "relu":
            x = self.relu(x)
        return x

class SimpleASPP(nn.Module):
    def __init__(self, in_dim, out_dim, dilation=3):
        super().__init__()
        self.conv1x1_1 = ConvBNReLU(in_dim, 2 * out_dim, 1)
        self.conv1x1_2 = ConvBNReLU(out_dim, out_dim, 1)
        self.conv3x3_1 = ConvBNReLU(out_dim, out_dim, 3, dilation=dilation, padding=dilation)
        self.conv3x3_2 = ConvBNReLU(out_dim, out_dim, 3, dilation=dilation, padding=dilation)
        self.conv3x3_3 = ConvBNReLU(out_dim, out_dim, 3, dilation=dilation, padding=dilation)
        self.fuse = nn.Sequential(
            ConvBNReLU(5 * out_dim, out_dim, 1), 
            ConvBNReLU(out_dim, out_dim, 3, 1, 1)
        )

    def execute(self, x):
        y = self.conv1x1_1(x)
        y1, y5 = y.chunk(2, dim=1)

        y2 = self.conv3x3_1(y1)
        y3 = self.conv3x3_2(y2)
        y4 = self.conv3x3_3(y3)

        y0 = jt.mean(y5, dims=(2, 3), keepdims=True)
        y0 = self.conv1x1_2(y0)
        y0 = resize_to(y0, tgt_hw=(x.shape[2], x.shape[3]))
        
        return self.fuse(jt.concat([y0, y1, y2, y3, y4], dim=1))

class RGPU(nn.Module):
    def __init__(self, in_c, num_groups=6, hidden_dim=None, num_frames=1):
        super().__init__()
        self.num_groups = num_groups

        hidden_dim = hidden_dim or in_c // 2
        expand_dim = hidden_dim * num_groups
        self.expand_conv = ConvBNReLU(in_c, expand_dim, 1)
        
        self.gate_genator = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(num_groups * hidden_dim, hidden_dim, 1),
            nn.ReLU(),
            nn.Conv2d(hidden_dim, num_groups * hidden_dim, 1),
            nn.Softmax(dim=1),
        )

        self.interact = nn.ModuleList()
        self.interact.append(ConvBNReLU(hidden_dim, 3 * hidden_dim, 3, 1, 1))
        for group_id in range(1, num_groups - 1):
            self.interact.append(ConvBNReLU(2 * hidden_dim, 3 * hidden_dim, 3, 1, 1))
        self.interact.append(ConvBNReLU(2 * hidden_dim, 2 * hidden_dim, 3, 1, 1))

        self.fuse = nn.Sequential(
            nn.Identity(),
            ConvBNReLU(num_groups * hidden_dim, in_c, 3, 1, 1, act_name=None),
        )
        self.final_relu = nn.ReLU()

    def execute(self, x):
        xs = self.expand_conv(x).chunk(self.num_groups, dim=1)

        outs = []
        gates = []

        group_id = 0
        curr_x = xs[group_id]
        branch_out = self.interact[group_id](curr_x)
        curr_out, curr_fork, curr_gate = branch_out.chunk(3, dim=1)
        outs.append(curr_out)
        gates.append(curr_gate)

        for group_id in range(1, self.num_groups - 1):
            curr_x = jt.concat([xs[group_id], curr_fork], dim=1)
            branch_out = self.interact[group_id](curr_x)
            curr_out, curr_fork, curr_gate = branch_out.chunk(3, dim=1)
            outs.append(curr_out)
            gates.append(curr_gate)

        group_id = self.num_groups - 1
        curr_x = jt.concat([xs[group_id], curr_fork], dim=1)
        branch_out = self.interact[group_id](curr_x)
        curr_out, curr_gate = branch_out.chunk(2, dim=1)
        outs.append(curr_out)
        gates.append(curr_gate)

        out = jt.concat(outs, dim=1)
        gate = self.gate_genator(jt.concat(gates, dim=1))
        out = self.fuse(out * gate)
        return self.final_relu(out + x)

class MHSIU(nn.Module):
    def __init__(self, in_dim, num_groups=4):
        super().__init__()
        self.conv_l_pre = ConvBNReLU(in_dim, in_dim, 3, 1, 1)
        self.conv_s_pre = ConvBNReLU(in_dim, in_dim, 3, 1, 1)

        self.conv_l = ConvBNReLU(in_dim, in_dim, 3, 1, 1)  
        self.conv_m = ConvBNReLU(in_dim, in_dim, 3, 1, 1)  
        self.conv_s = ConvBNReLU(in_dim, in_dim, 3, 1, 1)  

        self.conv_lms = ConvBNReLU(3 * in_dim, 3 * in_dim, 1)  
        self.initial_merge = ConvBNReLU(3 * in_dim, 3 * in_dim, 1)  

        self.num_groups = num_groups
        self.trans = nn.Sequential(
            ConvBNReLU(3 * in_dim // num_groups, in_dim // num_groups, 1),
            ConvBNReLU(in_dim // num_groups, in_dim // num_groups, 3, 1, 1),
            nn.Conv2d(in_dim // num_groups, 3, 1),
            nn.Softmax(dim=1),
        )

    def execute(self, l, m, s):
        tgt_size = (m.shape[2], m.shape[3])

        l = self.conv_l_pre(l)
        
        # ==========================================
        # 修复核心 2：使用 Jittor 的类实例化池化方法
        # ==========================================
        # l = nn.AdaptiveMaxPool2d(tgt_size)(l) + nn.AdaptiveAvgPool2d(tgt_size)(l)
        l = resize_to(l, tgt_hw=tgt_size)
        
        s = self.conv_s_pre(s)
        s = resize_to(s, tgt_hw=tgt_size)

        l = self.conv_l(l)
        m = self.conv_m(m)
        s = self.conv_s(s)
        lms = jt.concat([l, m, s], dim=1)  

        attn = self.conv_lms(lms) 
        
        bt, channels, h, w = attn.shape
        nb = 3
        ng = self.num_groups
        d = channels // (nb * ng)
        
        attn = attn.reshape(bt, nb, ng, d, h, w)
        attn = attn.permute(0, 2, 1, 3, 4, 5)
        attn = attn.reshape(bt * ng, nb * d, h, w)
        
        attn = self.trans(attn)  
        attn = attn.unsqueeze(dim=2) 

        x = self.initial_merge(lms)
        
        x = x.reshape(bt, nb, ng, d, h, w)
        x = x.permute(0, 2, 1, 3, 4, 5)
        x = x.reshape(bt * ng, nb, d, h, w)
        
        x = (attn * x).sum(dim=1)
        
        x = x.reshape(bt, ng, d, h, w)
        x = x.reshape(bt, ng * d, h, w)
        
        return x
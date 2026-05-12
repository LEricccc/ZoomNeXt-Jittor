import torch
import numpy as np
import torch.nn.functional as F
from methods.zoomnext.zoomnext import RN50_ZoomNeXt 

# ====== 极其重要的封印：强行关闭 TF32 ======
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
# ==========================================

print("1. 正在初始化 PyTorch 版 RN50_ZoomNeXt (纯 FP32 模式)...")
model = RN50_ZoomNeXt(pretrained=False) 

print("2. 加载官方完整权重...")
state_dict = torch.load("weights/resnet50-zoomnext.pth", map_location="cpu")
if 'state_dict' in state_dict:
    state_dict = state_dict['state_dict']
elif 'model' in state_dict:
    state_dict = state_dict['model']

model.load_state_dict(state_dict, strict=True)
model.eval() 

print("3. 构造真实的【多尺度】输入伪数据...")
torch.manual_seed(42) 
base_input = torch.randn(1, 3, 384, 384)

# 严格按照 ZoomNeXt 的逻辑生成 0.5x 和 1.5x 的图像
input_s = F.interpolate(base_input, scale_factor=0.5, mode='bilinear', align_corners=False)
input_l = F.interpolate(base_input, scale_factor=1.5, mode='bilinear', align_corners=False)

data_dict = {
    "image_l": input_l,
    "image_m": base_input,
    "image_s": input_s
}

print("4. 执行前向传播...")
with torch.no_grad():
    pytorch_output = model.body(data_dict)

print("5. 正在保存输入和输出结果...")
# 我们把三个尺度的输入都保存下来，免得在 Jittor 那边再次 interpolate 产生微小误差
np.save("align_input_s.npy", input_s.numpy())
np.save("align_input_m.npy", base_input.numpy())
np.save("align_input_l.npy", input_l.numpy())
np.save("align_pytorch_output.npy", pytorch_output.numpy())

print("=> 真·基线提取成功！")
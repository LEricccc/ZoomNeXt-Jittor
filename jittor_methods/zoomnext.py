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

class RN50_ZoomNeXt(nn.Module):
    def __init__(self, num_frames=1, input_norm=True, mid_dim=64, siu_groups=4, hmu_groups=6):
        super().__init__()
        # 1. 骨干网络
        self.encoder = ResNet50_Encoder()

        # 2. 交互与挖掘模块 (Level 5 -> Level 1)
        self.tra_5 = SimpleASPP(in_dim=2048, out_dim=mid_dim)
        self.siu_5 = MHSIU(mid_dim, siu_groups)
        self.hmu_5 = RGPU(mid_dim, hmu_groups, num_frames=num_frames)

        self.tra_4 = ConvBNReLU(1024, mid_dim, 3, 1, 1)
        self.siu_4 = MHSIU(mid_dim, siu_groups)
        self.hmu_4 = RGPU(mid_dim, hmu_groups, num_frames=num_frames)

        self.tra_3 = ConvBNReLU(512, mid_dim, 3, 1, 1)
        self.siu_3 = MHSIU(mid_dim, siu_groups)
        self.hmu_3 = RGPU(mid_dim, hmu_groups, num_frames=num_frames)

        self.tra_2 = ConvBNReLU(256, mid_dim, 3, 1, 1)
        self.siu_2 = MHSIU(mid_dim, siu_groups)
        self.hmu_2 = RGPU(mid_dim, hmu_groups, num_frames=num_frames)

        self.tra_1 = ConvBNReLU(64, mid_dim, 3, 1, 1)
        self.siu_1 = MHSIU(mid_dim, siu_groups)
        self.hmu_1 = RGPU(mid_dim, hmu_groups, num_frames=num_frames)

        # 3. 预处理与预测头
        self.normalizer = PixelNormalizer() if input_norm else nn.Identity()
        self.predictor = nn.Sequential(
            # nn.Upsample(scale_factor=2.0, mode="bilinear", align_corners=False),
            nn.Identity(),
            ConvBNReLU(64, 32, 3, 1, 1),
            nn.Conv2d(32, 1, 1)
        )

    def normalize_encoder(self, x):
        x = self.normalizer(x)
        return self.encoder(x)

    def execute(self, data):
        # 多尺度特征提取
        l_trans_feats = self.normalize_encoder(data["image_l"])
        m_trans_feats = self.normalize_encoder(data["image_m"])
        s_trans_feats = self.normalize_encoder(data["image_s"])

        # Level 5
        l, m, s = self.tra_5(l_trans_feats[4]), self.tra_5(m_trans_feats[4]), self.tra_5(s_trans_feats[4])
        lms = self.siu_5(l=l, m=m, s=s)
        x = self.hmu_5(lms)

        # Level 4
        l, m, s = self.tra_4(l_trans_feats[3]), self.tra_4(m_trans_feats[3]), self.tra_4(s_trans_feats[3])
        lms = self.siu_4(l=l, m=m, s=s)
        x = self.hmu_4(lms + resize_to(x, tgt_hw=(lms.shape[2], lms.shape[3])))

        # Level 3
        l, m, s = self.tra_3(l_trans_feats[2]), self.tra_3(m_trans_feats[2]), self.tra_3(s_trans_feats[2])
        lms = self.siu_3(l=l, m=m, s=s)
        x = self.hmu_3(lms + resize_to(x, tgt_hw=(lms.shape[2], lms.shape[3])))

        # Level 2
        l, m, s = self.tra_2(l_trans_feats[1]), self.tra_2(m_trans_feats[1]), self.tra_2(s_trans_feats[1])
        lms = self.siu_2(l=l, m=m, s=s)
        x = self.hmu_2(lms + resize_to(x, tgt_hw=(lms.shape[2], lms.shape[3])))

        # Level 1
        l, m, s = self.tra_1(l_trans_feats[0]), self.tra_1(m_trans_feats[0]), self.tra_1(s_trans_feats[0])
        lms = self.siu_1(l=l, m=m, s=s)
        x = self.hmu_1(lms + resize_to(x, tgt_hw=(lms.shape[2], lms.shape[3])))

        # 1. 严格按照 PyTorch 逻辑，先精确放大 2 倍 (96x96 -> 192x192)
        h_2x, w_2x = x.shape[2] * 2, x.shape[3] * 2
        x_192 = nn.interpolate(x, size=(h_2x, w_2x), mode="bilinear", align_corners=False)
        
        # 2. 在 192x192 的正确分辨率下执行 Predictor 的卷积运算
        pred_192 = self.predictor(x_192)
        
        # 3. 最后再平滑拉伸到原图 384x384 的尺寸作为最终掩码
        tgt_hw = (data["image_m"].shape[2], data["image_m"].shape[3])
        pred_384 = nn.interpolate(pred_192, size=tgt_hw, mode="bilinear", align_corners=False)

        # 输出预测掩码
        return pred_384


import os
import cv2
import numpy as np
import py_sod_metrics as metrics
from tqdm import tqdm

def main():
    # ==========================================
    # 1. 配置路径 (请确保与你的实际路径一致)
    # ==========================================
    gt_dir = "./mini_data/test/GT"
    # 这里指向你 Jittor 跑出来的预测图文件夹
    pred_dir = "./outputs/predictions_pytorch/COD10K_Test"
    # pred_dir = "./outputs/predictions/COD10K_Test"

    print(f"=> 正在加载 Ground Truth 目录: {gt_dir}")
    print(f"=> 正在加载 Predictions 目录: {pred_dir}")

    # 获取所有测试图片的名称
    img_names = [f for f in os.listdir(gt_dir) if f.endswith('.png')]
    if not img_names:
        print("❌ 找不到 Ground Truth 图片，请检查路径！")
        return

    # ==========================================
    # 2. 初始化评测器
    # ==========================================
    FM = metrics.Fmeasure()
    WFM = metrics.WeightedFmeasure()
    SM = metrics.Smeasure()
    MAE = metrics.MAE()
    # EM = metrics.Emeasure() # 如果你需要 E-measure 也可以打开

    # ==========================================
    # 3. 核心计算循环
    # ==========================================
    for img_name in tqdm(img_names, desc="[Calculating Metrics]"):
        gt_path = os.path.join(gt_dir, img_name)
        # 你的预测图可能和 GT 名字一样，直接拼接
        pred_path = os.path.join(pred_dir, img_name)

        if not os.path.exists(pred_path):
            # 如果预测图是 jpg 后缀，尝试替换后缀寻找
            pred_path = pred_path.replace('.png', '.jpg')
            if not os.path.exists(pred_path):
                print(f"\n⚠️ 警告: 找不到对应的预测图 {img_name}，已跳过。")
                continue

       # 读取灰度图
        gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
        pred = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)

        # 尺寸对齐保护
        if gt.shape != pred.shape:
            pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)

        # ==========================================
        # 🌟 修复 Bug：彻底对齐 PyTorch 原作者的二值化逻辑
        # 绝不能把数值变成 0 和 1，必须是 0 和 255！
        # ==========================================
        gt[gt > 0] = 255  
        
        # pred 保持 0-255 原样不动，直接喂给评测器即可
        # ==========================================

        # ==========================================
        # 喂给计算器 (四大指标，一个都不能少！)
        # ==========================================
        FM.step(pred=pred, gt=gt)
        WFM.step(pred=pred, gt=gt)
        SM.step(pred=pred, gt=gt)   # 🌟 补上这句！
        MAE.step(pred=pred, gt=gt)  # 🌟 补上这句！

    # ==========================================
    # 4. 获取最终结果
    # ==========================================
    sm = SM.get_results()['sm']
    wfm = WFM.get_results()['wfm']
    mae = MAE.get_results()['mae']
    
    # F-measure 会返回一个包含不同阈值下结果的字典
    fm_info = FM.get_results()
    mean_f = fm_info['fm']['curve'].mean() # 也可以用 fm_info['fm']['mean']，取决于库的版本
    max_f = fm_info['fm']['curve'].max()

    print("\n" + "="*50)
    print("✅ Pytorch 模型评估完成！")
    # print("✅ Jittor 模型评估完成！")
    print("="*50)
    # 以与 PyTorch 日志完全一致的格式打印，方便你直接复制
    print(f"sm: {sm:.3f}, wfm: {wfm:.3f}, mae: {mae:.3f}, avgfmeasure: {mean_f:.3f}, maxfmeasure: {max_f:.3f}")

if __name__ == "__main__":
    main()
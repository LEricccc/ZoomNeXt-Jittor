import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
from tqdm import tqdm  # 引入进度条库

def find_top_k_best_images(gt_dir, pt_dir, k=5):
    """
    遍历目录，对比 PyTorch 预测图与真实标签 (GT)，找出 MAE 最小的前 K 张图片
    """
    results = []
    
    # 获取所有测试图片的名称
    img_files = [f for f in os.listdir(gt_dir) if f.endswith('.png')]
    print(f"🔍 开始在 {len(img_files)} 张图片中寻找 PyTorch 预测效果最好的前 {k} 张...")

    for img_file in tqdm(img_files, desc="[Evaluating PyTorch Performance]"):
        gt_path = os.path.join(gt_dir, img_file)
        pt_path = os.path.join(pt_dir, img_file)

        # 跳过缺失的文件
        if not os.path.exists(pt_path):
            continue

        # 读取并归一化到 0~1
        gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        pt_pred = cv2.imread(pt_path, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0

        # 计算 PyTorch 预测图与 GT 之间的平均绝对误差 (MAE)
        mae = np.mean(np.abs(gt - pt_pred))
        
        results.append((img_file[:-4], mae))

    # 按 MAE 从小到大排序（误差越小效果越好），截取前 K 个
    results.sort(key=lambda x: x[1])
    return results[:k]

def draw_pytorch_result(img_name, mae_score, rank):
    gt_path = f"/hy-tmp/CAMO/GT/{img_name}.png"
    # 替换为 PyTorch 的预测结果路径
    pt_path = f"./outputs/predictions_pytorch/COD10K_Test_all/{img_name}.png"

    # 1. 安全检查
    for p in [gt_path, pt_path]:
        if not os.path.exists(p):
            print(f"❌ 找不到图片: {p}")
            return

    # 2. 读取图像
    gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
    pt_pred = cv2.imread(pt_path, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0

    # 3. 计算预测与 GT 的误差热力图 (直观展示哪里没预测准)
    gt_norm = gt.astype(np.float32) / 255.0
    diff = np.abs(gt_norm - pt_pred)
    heatmap_raw = np.clip(diff * 255, 0, 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(heatmap_raw, cv2.COLORMAP_JET)

    # 4. 画布排版 (1x3 布局)
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"]})
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), dpi=300)
    
    axes[0].imshow(gt, cmap='gray'); axes[0].set_title('Ground Truth', fontsize=16)
    axes[1].imshow(pt_pred, cmap='gray'); axes[1].set_title('PyTorch Prediction', fontsize=16)
    
    # 动态生成热力图标题，包含排名和具体的 MAE 分数
    title_str = f'Error Heatmap (|GT-PT|)\n(MAE: {mae_score:.6f})'
    axes[2].imshow(cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB))
    axes[2].set_title(title_str, fontsize=14)

    for ax in axes:
        ax.axis('off')

    plt.tight_layout()
    
    # 🌟 修改为 top_five_pt 文件夹，与 Jittor 的结果区分开
    save_dir = "./outputs/top_five/pytorch"
    os.makedirs(save_dir, exist_ok=True)
    save_path = f'{save_dir}/Rank{rank}_{img_name}_MAE_{mae_score:.4f}.png'
    
    plt.savefig(save_path, bbox_inches='tight')
    plt.close(fig)  # 释放内存
    print(f"🔥 Top {rank} 结果图生成成功: {save_path}")

if __name__ == "__main__":
    # 配置目录路径
    gt_dir = "/hy-tmp/CAMO/GT"
    # 指向 PyTorch 的预测输出文件夹
    pt_dir = "./outputs/predictions_pytorch/COD10K_Test_all" 

    # 1. 海选找出 MAE 最低的前 5 张图片
    top_k_results = find_top_k_best_images(gt_dir, pt_dir, k=5)

    if top_k_results:
        print(f"\n🏆 寻宝结束！找到 PyTorch 预测效果最好的 5 张图片：")
        
        # 2. 遍历这前 5 名，挨个画图保存
        for rank, (img_name, mae) in enumerate(top_k_results, start=1):
            print(f"  [{rank}/5] 正在处理: {img_name} (MAE: {mae:.8f})")
            draw_pytorch_result(img_name, mae, rank)
    else:
        print("❌ 未能找到有效的测试图片，请检查目录路径是否正确。")
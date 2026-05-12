import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
from tqdm import tqdm  # 引入进度条库

def find_top_k_best_images(gt_dir, jt_dir, k=5):
    """
    遍历目录，对比 Jittor 预测图与真实标签 (GT)，找出 MAE 最小的前 K 张图片
    """
    results = []
    
    # 获取所有测试图片的名称
    img_files = [f for f in os.listdir(gt_dir) if f.endswith('.png')]
    print(f"🔍 开始在 {len(img_files)} 张图片中寻找 Jittor 预测效果最好的前 {k} 张...")

    for img_file in tqdm(img_files, desc="[Evaluating Jittor Performance]"):
        gt_path = os.path.join(gt_dir, img_file)
        jt_path = os.path.join(jt_dir, img_file)

        # 跳过缺失的文件
        if not os.path.exists(jt_path):
            continue

        # 读取并归一化到 0~1
        gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        jt_pred = cv2.imread(jt_path, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0

        # 计算 Jittor 预测图与 GT 之间的平均绝对误差 (MAE)
        mae = np.mean(np.abs(gt - jt_pred))
        
        results.append((img_file[:-4], mae))

    # 按 MAE 从小到大排序（误差越小效果越好），截取前 K 个
    results.sort(key=lambda x: x[1])
    return results[:k]

def draw_jittor_result(img_name, mae_score, rank):
    gt_path = f"/hy-tmp/CAMO/GT/{img_name}.png"
    jt_path = f"./outputs/predictions/COD10K_Test_all/{img_name}.png"

    # 1. 安全检查
    for p in [gt_path, jt_path]:
        if not os.path.exists(p):
            print(f"❌ 找不到图片: {p}")
            return

    # 2. 读取图像
    gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
    jt_pred = cv2.imread(jt_path, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0

    # 3. 计算预测与 GT 的误差热力图 (直观展示哪里没预测准)
    gt_norm = gt.astype(np.float32) / 255.0
    diff = np.abs(gt_norm - jt_pred)
    heatmap_raw = np.clip(diff * 255, 0, 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(heatmap_raw, cv2.COLORMAP_JET)

    # 4. 画布排版 (改为 1x3 的布局)
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"]})
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), dpi=300)
    
    axes[0].imshow(gt, cmap='gray'); axes[0].set_title('Ground Truth', fontsize=16)
    axes[1].imshow(jt_pred, cmap='gray'); axes[1].set_title('Jittor Prediction', fontsize=16)
    
    # 动态生成热力图标题，包含排名和具体的 MAE 分数
    title_str = f'Error Heatmap (|GT-JT|)\n(MAE: {mae_score:.6f})'
    axes[2].imshow(cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB))
    axes[2].set_title(title_str, fontsize=14)

    for ax in axes:
        ax.axis('off')

    plt.tight_layout()
    
    # 🌟 将排名和分数直接写进文件名中，防止覆盖，也方便你挑选
    save_path = f'./outputs/top_five/Rank{rank}_{img_name}_MAE_{mae_score:.4f}.png'
    plt.savefig(save_path, bbox_inches='tight')
    plt.close(fig)  # 释放内存，防止连续画 5 张图导致内存警告
    print(f"🔥 Top {rank} 结果图生成成功: {save_path}")

if __name__ == "__main__":
    # 配置你的目录路径
    # gt_dir = "./mini_data/test/GT"
    gt_dir = "/hy-tmp/CAMO/GT"
    jt_dir = "./outputs/predictions/COD10K_Test_all"
    
    # 确保输出目录存在
    os.makedirs("./outputs", exist_ok=True)

    # 1. 海选找出 MAE 最低的前 5 张图片
    top_k_results = find_top_k_best_images(gt_dir, jt_dir, k=5)

    if top_k_results:
        print(f"\n🏆 寻宝结束！找到 Jittor 预测效果最好的 5 张图片：")
        
        # 2. 遍历这前 5 名，挨个画图保存
        for rank, (img_name, mae) in enumerate(top_k_results, start=1):
            print(f"  [{rank}/5] 正在处理: {img_name} (MAE: {mae:.8f})")
            draw_jittor_result(img_name, mae, rank)
    else:
        print("❌ 未能找到有效的测试图片，请检查目录路径是否正确。")
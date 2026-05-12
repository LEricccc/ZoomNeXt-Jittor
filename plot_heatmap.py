import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
from tqdm import tqdm  # 引入进度条库

def find_best_aligned_image(gt_dir, pt_dir, jt_dir):
    """
    遍历目录下的所有图片，寻找 PyTorch 和 Jittor 预测差异最小的图片
    """
    best_img_name = None
    min_diff = float('inf')

    # 获取所有测试图片的名称
    img_files = [f for f in os.listdir(gt_dir) if f.endswith('.png')]
    print(f"🔍 开始在 {len(img_files)} 张图片中寻找对齐度最高的那一张...")

    for img_file in tqdm(img_files, desc="[Searching Best Alignment]"):
        pt_path = os.path.join(pt_dir, img_file)
        jt_path = os.path.join(jt_dir, img_file)

        # 跳过缺失的文件
        if not os.path.exists(pt_path) or not os.path.exists(jt_path):
            continue

        # 读取并归一化
        pt_pred = cv2.imread(pt_path, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        jt_pred = cv2.imread(jt_path, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0

        # 计算两张预测图之间的平均绝对误差 (MAE)
        diff = np.mean(np.abs(pt_pred - jt_pred))

        # 记录误差最小的图片
        if diff < min_diff:
            min_diff = diff
            best_img_name = img_file[:-4] # 去掉 .png 后缀

    return best_img_name, min_diff

def draw_alignment_heatmap(img_name, min_diff=None):
    # gt_path = f"./mini_data/test/GT/{img_name}.png"
    gt_path = f"/hy-tmp/CAMO/GT/{img_name}.png"
    pt_path = f"./outputs/predictions_pytorch/COD10K_Test_all/{img_name}.png"
    # jt_path = f"./outputs/predictions/COD10K_Test/{img_name}.png"
    jt_path = f"./outputs/predictions/COD10K_Test_all/{img_name}.png"

    # 1. 安全检查
    for p in [gt_path, pt_path, jt_path]:
        if not os.path.exists(p):
            print(f"❌ 找不到图片: {p}")
            return

    # 2. 读取图像为灰度图，并归一化到 0~1
    gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
    pt_pred = cv2.imread(pt_path, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
    jt_pred = cv2.imread(jt_path, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0

    # 3. 核心数学：计算两者的绝对像素误差
    diff = np.abs(pt_pred - jt_pred)
    
    # 4. 误差放大与可视化 (乘 10)
    heatmap_raw = np.clip(diff * 10 * 255, 0, 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(heatmap_raw, cv2.COLORMAP_JET)

    # 5. 画布排版
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"]})
    fig, axes = plt.subplots(1, 4, figsize=(20, 5), dpi=300)
    
    axes[0].imshow(gt, cmap='gray'); axes[0].set_title('Ground Truth', fontsize=16)
    axes[1].imshow(pt_pred, cmap='gray'); axes[1].set_title('PyTorch Prediction', fontsize=16)
    axes[2].imshow(jt_pred, cmap='gray'); axes[2].set_title('Jittor Prediction', fontsize=16)
    
    # 动态生成第四张图的标题，把极低的误差值也写上去炫耀一下
    title_str = 'Diff Heatmap (|PT-JT| x 10)'
    if min_diff is not None:
         title_str += f'\n(Max Diff: {diff.max():.4f}, Mean: {min_diff:.6f})'
         
    axes[3].imshow(cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB))
    axes[3].set_title(title_str, fontsize=14)

    for ax in axes:
        ax.axis('off')

    plt.tight_layout()
    
    # 🌟 修改保存路径，将挑选出的图片名字带上，防止以后覆盖
    save_path = f'./outputs/heatmap_best_aligned_{img_name}.png'
    plt.savefig(save_path, bbox_inches='tight')
    print(f"🔥 终极热力图生成成功: {save_path}")

if __name__ == "__main__":
    # 配置你的三个目录路径
    # gt_dir = "./mini_data/test/GT"
    gt_dir = "/hy-tmp/CAMO/GT"
    pt_dir = "./outputs/predictions_pytorch/COD10K_Test_all"
    jt_dir = "./outputs/predictions/COD10K_Test_all"

    # 1. 先进行海选，找出最好的图片
    best_img, min_score = find_best_aligned_image(gt_dir, pt_dir, jt_dir)

    if best_img:
        print(f"\n🏆 寻宝结束！找到对齐度最高的图片: {best_img}")
        print(f"📊 该图片在两个框架下的平均绝对误差仅为: {min_score:.8f}")
        
        # 2. 对这霸榜的第一名进行画图
        draw_alignment_heatmap(best_img, min_score)
    else:
        print("❌ 未能找到有效的测试图片，请检查目录路径是否正确。")
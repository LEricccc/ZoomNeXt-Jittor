import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
from tqdm import tqdm  # 引入进度条库

def find_best_aligned_images(gt_dir, pt_dir, jt_dir, top_k=5):
    """
    遍历目录，寻找 GT、PyTorch预测图 和 Jittor预测图 三者相似度最高（综合误差最小）的前 k 张图片
    """
    results = [] # 用来存储 (综合误差, 图片名, pt-gt误差, jt-gt误差, pt-jt误差)

    # 获取所有测试图片的名称
    img_files = [f for f in os.listdir(gt_dir) if f.endswith('.png')]
    print(f"🔍 开始在 {len(img_files)} 张图片中寻找 GT、PT、JT 三者高度一致的前 {top_k} 张...")

    for img_file in tqdm(img_files, desc="[Searching Best Alignment]"):
        gt_path = os.path.join(gt_dir, img_file)
        pt_path = os.path.join(pt_dir, img_file)
        jt_path = os.path.join(jt_dir, img_file)

        # 跳过任何缺失的文件
        if not os.path.exists(gt_path) or not os.path.exists(pt_path) or not os.path.exists(jt_path):
            continue

        # 读取并归一化三张图片
        gt_img = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        pt_pred = cv2.imread(pt_path, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        jt_pred = cv2.imread(jt_path, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0

        # 计算两两之间的平均绝对误差 (MAE)
        mae_pt_gt = np.mean(np.abs(pt_pred - gt_img))
        mae_jt_gt = np.mean(np.abs(jt_pred - gt_img))
        mae_pt_jt = np.mean(np.abs(pt_pred - jt_pred))

        # 核心修改：以“三者的两两误差之和”作为最终评判标准
        total_diff = mae_pt_gt + mae_jt_gt + mae_pt_jt

        # 将当前结果存入列表
        img_name = img_file[:-4] # 去掉 .png 后缀
        results.append((total_diff, img_name, mae_pt_gt, mae_jt_gt, mae_pt_jt))

    # 按综合误差从小到大排序，并截取前 top_k 个
    results.sort(key=lambda x: x[0])
    return results[:top_k]

def draw_alignment_heatmap(img_name, scores):
    # 解析传过来的评分数据
    total_diff, mae_pt_gt, mae_jt_gt, mae_pt_jt = scores

    gt_path = f"/hy-tmp/CAMO/GT/{img_name}.png"
    pt_path = f"./outputs/predictions_pytorch/COD10K_Test_all/{img_name}.png"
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

    # 3. 计算 PT 和 JT 之间的差异，用于画第 4 张热力图
    diff = np.abs(pt_pred - jt_pred)
    
    # 4. 误差放大与可视化 (乘 10)
    heatmap_raw = np.clip(diff * 10 * 255, 0, 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(heatmap_raw, cv2.COLORMAP_JET)

    # 5. 画布排版
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"]})
    fig, axes = plt.subplots(1, 4, figsize=(20, 5), dpi=300)
    
    axes[0].imshow(gt, cmap='gray'); axes[0].set_title('Ground Truth', fontsize=16)
    
    # 标题加入与 GT 的各自误差
    axes[1].imshow(pt_pred, cmap='gray'); axes[1].set_title(f'PyTorch Pred\n(MAE vs GT: {mae_pt_gt:.4f})', fontsize=14)
    axes[2].imshow(jt_pred, cmap='gray'); axes[2].set_title(f'Jittor Pred\n(MAE vs GT: {mae_jt_gt:.4f})', fontsize=14)
    
    # 第四张图展示 PT 和 JT 的误差，并附上三者综合得分
    title_str = f'Diff Heatmap (|PT-JT| x 10)\n(PT-JT MAE: {mae_pt_jt:.4f} | Total Diff: {total_diff:.4f})'
    axes[3].imshow(cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB))
    axes[3].set_title(title_str, fontsize=12)

    for ax in axes:
        ax.axis('off')

    plt.tight_layout()
    
    # 🌟 确保保存目录存在
    save_dir = './outputs/top_five/comparison'
    os.makedirs(save_dir, exist_ok=True)
    
    save_path = f'{save_dir}/heatmap_best_aligned_{img_name}.png'
    plt.savefig(save_path, bbox_inches='tight')
    plt.close(fig) # 防止连环画图卡内存
    print(f"🔥 终极热力图生成成功: {save_path}")

if __name__ == "__main__":
    # 配置你的三个目录路径
    gt_dir = "/hy-tmp/CAMO/GT"
    pt_dir = "./outputs/predictions_pytorch/COD10K_Test_all"
    jt_dir = "./outputs/predictions/COD10K_Test_all"

    # 1. 先进行海选，找出最好的前 5 张图片
    top_5_images = find_best_aligned_images(gt_dir, pt_dir, jt_dir, top_k=5)

    if top_5_images:
        print(f"\n🏆 寻宝结束！GT、PyTorch、Jittor 三者高度一致的前 5 名如下：")
        
        # 2. 遍历这前 5 名，依次输出成绩并画图
        for rank, (total_diff, img_name, mae_pt_gt, mae_jt_gt, mae_pt_jt) in enumerate(top_5_images, start=1):
            print(f"\n第 {rank} 名: {img_name}")
            print(f"  ├─ PT vs GT 误差: {mae_pt_gt:.6f}")
            print(f"  ├─ JT vs GT 误差: {mae_jt_gt:.6f}")
            print(f"  ├─ PT vs JT 误差: {mae_pt_jt:.6f}")
            print(f"  └─ 综合总误差: {total_diff:.6f}")
            
            # 将误差打包成 tuple 传给画图函数
            scores = (total_diff, mae_pt_gt, mae_jt_gt, mae_pt_jt)
            draw_alignment_heatmap(img_name, scores)
            
    else:
        print("❌ 未能找到有效的测试图片，请检查目录路径是否正确。")
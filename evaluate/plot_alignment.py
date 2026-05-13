import re
import matplotlib.pyplot as plt

# ==========================================
# 1. 指数移动平均 (EMA) 平滑函数
# 作用：消除单步迭代的锯齿抖动，显示真实的下降趋势
# ==========================================
def smooth_curve(points, factor=0.9):
    smoothed_points = []
    for point in points:
        if smoothed_points:
            previous = smoothed_points[-1]
            smoothed_points.append(previous * factor + point * (1 - factor))
        else:
            smoothed_points.append(point)
    return smoothed_points

# ==========================================
# 2. 日志解析器
# ==========================================
def extract_losses(log_file):
    losses = []
    # 这个正则会抓取类似 "Loss: 0.4567" 或 "loss: 0.4567" 后面的数字
    loss_pattern = re.compile(r'[Ll]oss:\s*([0-9]+\.[0-9]+)')
    
    with open(log_file, 'r', encoding='utf-8') as f:
        for line in f:
            match = loss_pattern.search(line)
            if match:
                losses.append(float(match.group(1)))
    return losses

# ==========================================
# 3. 主绘图逻辑
# ==========================================
def main():
    # 替换为你实际的日志文件路径
    pytorch_log_path = "log_pytorch.txt"
    jittor_log_path = "log_jittor.txt"

    print("=> 正在解析日志文件...")
    try:
        pt_losses = extract_losses(pytorch_log_path)
        jt_losses = extract_losses(jittor_log_path)
    except FileNotFoundError as e:
        print(f"❌ 找不到日志文件: {e}")
        return

    print(f"=> PyTorch 提取到 {len(pt_losses)} 个 Loss 记录")
    print(f"=> Jittor 提取到 {len(jt_losses)} 个 Loss 记录")

    # 对齐长度（防止两边打印频率不同导致画图报错）
    min_len = min(len(pt_losses), len(jt_losses))
    pt_losses = pt_losses[:min_len]
    jt_losses = jt_losses[:min_len]

    # 应用平滑 (factor 越接近 1，曲线越平滑。推荐 0.85 ~ 0.95)
    print("=> 正在应用 EMA 曲线平滑...")
    pt_smoothed = smooth_curve(pt_losses, factor=0.9)
    jt_smoothed = smooth_curve(jt_losses, factor=0.9)

    # 开始绘图
    plt.figure(figsize=(12, 6), dpi=150)
    
    # 画带透明度的原始抖动曲线（作为背景）
    plt.plot(pt_losses, color='blue', alpha=0.2, linewidth=0.5, label='PyTorch (Raw)')
    plt.plot(jt_losses, color='red', alpha=0.2, linewidth=0.5, label='Jittor (Raw)')
    
    # 画平滑后的主干曲线
    plt.plot(pt_smoothed, color='blue', alpha=1.0, linewidth=2, label='PyTorch (Smoothed)')
    plt.plot(jt_smoothed, color='red', alpha=1.0, linewidth=2, label='Jittor (Smoothed)')

    # 图表装饰
    plt.title('Loss Trajectory Alignment: PyTorch vs Jittor', fontsize=16, fontweight='bold')
    plt.xlabel('Iterations', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.legend(loc='upper right', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    
    # 限制 y 轴范围，去掉一开始几步的离谱高值，让主干部分更清晰
    plt.ylim(0, max(max(pt_smoothed), max(jt_smoothed)) * 1.1)

    # 保存图片
    save_path = "loss_alignment_comparison.png"
    plt.savefig(save_path, bbox_inches='tight')
    print(f"🎉 对齐曲线图已生成: {save_path}")

if __name__ == "__main__":
    main()
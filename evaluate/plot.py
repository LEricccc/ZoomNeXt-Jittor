import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# 1. 设置学术级全局绘图风格
# ==========================================
plt.rcParams.update({
    "font.family": "serif",           # 衬线字体
    # "font.serif": ["Times New Roman"],# 顶会标配字体
    "font.size": 12,
    "axes.titlesize": 14,             # 子图标题大小
    "axes.labelsize": 12,             # 坐标轴标签大小
    "legend.fontsize": 11,
    "figure.dpi": 300                 # 高清输出
})

# ==========================================
# 2. 定义单个子图的绘制函数
# ==========================================
def plot_subplot(ax, jt_csv, pt_csv, title, ylabel, smoothing=0.8, is_lr=False):
    """
    ax: matplotlib 的子图对象
    jt_csv, pt_csv: 数据路径
    smoothing: 指数移动平均的平滑度 (0~1)
    is_lr: 是否为学习率图 (学习率图不需要平滑和浅色毛刺)
    """
    try:
        df_jt = pd.read_csv(jt_csv)
        df_pt = pd.read_csv(pt_csv)
    except FileNotFoundError:
        ax.text(0.5, 0.5, f"Missing Data:\n{jt_csv} or {pt_csv}", ha='center', va='center')
        return

    # 绘制背景的原始数据 (浅色毛刺)
    if not is_lr:
        ax.plot(df_jt['Step'], df_jt['Value'], color='#E24A33', alpha=0.2, linewidth=1)
        ax.plot(df_pt['Step'], df_pt['Value'], color='#348ABD', alpha=0.2, linewidth=1)

    # 计算平滑数据 (如果不是 LR 图)
    if is_lr:
        y_jt = df_jt['Value']
        y_pt = df_pt['Value']
    else:
        y_jt = df_jt['Value'].ewm(alpha=1-smoothing).mean()
        y_pt = df_pt['Value'].ewm(alpha=1-smoothing).mean()

    # 绘制核心对比曲线
    ax.plot(df_jt['Step'], y_jt, color='#E24A33', label='Jittor (Ours)', linewidth=2)
    ax.plot(df_pt['Step'], y_pt, color='#348ABD', label='PyTorch (Baseline)', linewidth=2, linestyle='--')

    # 图表美化
    ax.set_title(title, fontweight='bold')
    ax.set_xlabel('Training Steps')
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle='--', alpha=0.6)
    
    # 动态调整图例位置
    loc = 'upper right' if title != "Training Loss" else 'top right'
    ax.legend(loc='best', frameon=True, edgecolor='black')

    # 🌟 亮点：自动标注 4166 步的“学习率衰减”事件
    if title in ["(b) Learning Rate", "(a) Training Loss"]:
        ax.axvline(x=4166, color='gray', linestyle=':', linewidth=1.5)
        if title == "(b) Learning Rate":
            # 在虚线旁边写上文字提示
            ax.text(4300, ax.get_ylim()[1]*0.8, "LR Decay\n(Step 4166)", color='dimgray', fontsize=10)

# ==========================================
# 3. 创建 2x2 画布并分配数据
# ==========================================
def main():
    # figsize=(宽度, 高度)，可以根据需要微调
    fig, axs = plt.subplots(2, 2, figsize=(14, 10))
    
    print("⏳ 正在读取数据并绘制图表...")

    # [左上] (a) Loss 图
    plot_subplot(axs[0, 0], 'loss_jt.csv', 'loss_pt.csv', 
                 title="(a) Training Loss", ylabel="Total Loss", smoothing=0.8)

    # [右上] (b) LR 图 (不需要平滑)
    plot_subplot(axs[0, 1], 'lr_jt.csv', 'lr_pt.csv', 
                 title="(b) Learning Rate", ylabel="LR (Decoder)", smoothing=0, is_lr=True)

    # [左下] (c) 显存图
    plot_subplot(axs[1, 0], 'mem_jt.csv', 'mem_pt.csv', 
                 title="(c) GPU Memory Allocated", ylabel="Memory (MB)", smoothing=0.8)

    # [右下] (d) 耗时图
    plot_subplot(axs[1, 1], 'time_jt.csv', 'time_pt.csv', 
                 title="(d) Iteration Time", ylabel="Time (Seconds/Iter)", smoothing=0.8)

    # 自动调整子图间距，防止文字重叠
    plt.tight_layout(pad=2.0)

    # 保存为高清矢量图 PDF 和常用 PNG
    # save_pdf = "comprehensive_alignment.pdf"
    save_png = "comprehensive_alignment.png"
    # plt.savefig(save_pdf, bbox_inches='tight')
    plt.savefig(save_png, bbox_inches='tight')
    
    print(f"✅ 绘制成功！图片已保存为: {save_png}")
    plt.show()

if __name__ == "__main__":
    main()
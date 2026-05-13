import matplotlib.pyplot as plt
import numpy as np

# 1. 填入你跑出来的真实评测数据
metrics = ['S-measure', 'Weighted F', 'MAE', 'Mean F', 'Max F']
pytorch_scores = [0.493, 0.114, 0.095, 0.154, 0.190]
jittor_scores  = [0.448, 0.075, 0.149, 0.098, 0.163]

x = np.arange(len(metrics))
width = 0.35  # 柱子的宽度

fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
rects1 = ax.bar(x - width/2, pytorch_scores, width, label='PyTorch (Baseline)', color='#4c72b0')
rects2 = ax.bar(x + width/2, jittor_scores, width, label='Jittor (Ours)', color='#dd8452')

ax.set_ylabel('Scores')
ax.set_title('Quantitative Alignment on COD10K-Test')
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.legend()

# 在柱子上打上具体数值
ax.bar_label(rects1, padding=3, fmt='%.3f')
ax.bar_label(rects2, padding=3, fmt='%.3f')

fig.tight_layout()
plt.savefig('./outputs/metrics_alignment.png')
print("📊 指标对比图已保存至 ./outputs/metrics_alignment.png")
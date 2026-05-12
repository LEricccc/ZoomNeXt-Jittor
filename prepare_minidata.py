import os
import shutil

print("1. 正在初始化路径...")
# 你的 U盘/D盘 原始数据路径
src_imgs = '/mnt/d/data/COD-TestDataset/COD-TestDataset/COD10K/Imgs'
src_gts = '/mnt/d/data/COD-TestDataset/COD-TestDataset/COD10K/GT'

# WSL 内部的微型数据集目标路径
dst_train_img = './mini_data/train/Image'
dst_train_gt = './mini_data/train/GT'
dst_test_img = './mini_data/test/Image'
dst_test_gt = './mini_data/test/GT'

# 自动创建所需的所有文件夹
for path in [dst_train_img, dst_train_gt, dst_test_img, dst_test_gt]:
    os.makedirs(path, exist_ok=True)

print("2. 正在读取并排序原始图片...")
# 获取所有图片并排序，保证每次切分的结果都一样
images = sorted([f for f in os.listdir(src_imgs) if f.endswith(('.jpg', '.png'))])

if len(images) < 600:
    print(f"警告：原始图片总数 ({len(images)}) 少于 600 张！将尽可能多地复制。")

# 切分列表：前 500 张给 Train，第 501-600 张给 Test
train_imgs = images[:500]
test_imgs = images[500:600]

def copy_files(img_list, dst_img_dir, dst_gt_dir, phase_name):
    print(f"3. 开始复制 {phase_name} 数据...")
    success_count = 0
    for img_name in img_list:
        img_path = os.path.join(src_imgs, img_name)
        
        # COD10K 数据集的特点：图片是 .jpg，GT 是对应的 .png
        name_without_ext = os.path.splitext(img_name)[0]
        gt_name = name_without_ext + '.png' 
        gt_path = os.path.join(src_gts, gt_name)

        if os.path.exists(gt_path):
            shutil.copy(img_path, os.path.join(dst_img_dir, img_name))
            shutil.copy(gt_path, os.path.join(dst_gt_dir, gt_name))
            success_count += 1
        else:
            print(f"找不到对应的 GT 掩码: {gt_name}")
            
    print(f"-> {phase_name} 复制完成！共成功复制 {success_count} 对图像/掩码。")

# 执行复制
copy_files(train_imgs, dst_train_img, dst_train_gt, "Train (500张)")
copy_files(test_imgs, dst_test_img, dst_test_gt, "Test (100张)")

print("所有数据准备完毕！")
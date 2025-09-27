import os
import torch
import pandas as pd
import cv2  # 用于图像调整大小
from metric import read_image, calc

# 设置输入文件夹路径
ir_folder = "/root/autodl-tmp/CMfused19/data/testdata/Road/ir"
vis_folder = "/root/autodl-tmp/CMfused19/data/testdata/Road/vi"
fuse_folder = "/root/autodl-tmp/CMfused19/data/testdata/Road-Test/root_autodl-tmp_CMfused19_WOA_chaocan_2_weight_evolve"

# 结果保存的路径
results_path = "/root/autodl-tmp/CMfused19/Road.xlsx"

# 如果结果文件存在，删除它以便重新创建一个新的
if os.path.exists(results_path):
    os.remove(results_path)

# 获取文件夹中的图像文件列表
ir_files = sorted(os.listdir(ir_folder))
vis_files = sorted(os.listdir(vis_folder))
fuse_files = sorted(os.listdir(fuse_folder))
print(f"IR files count: {len(ir_files)}")
print(f"VIS files count: {len(vis_files)}")
print(f"FUSE files count: {len(fuse_files)}")

# 检查文件数量是否一致
assert len(ir_files) == len(vis_files) == len(fuse_files), "IR, VIS, and FUSE folder must have the same number of files"

# 初始化一个字典，用于保存结果
metrics_results = {
    'filename': [],
    'SF': [],
    'EN': [],
    'AG': [],
    'SD': [],
    'CE': [],
    'CC': [],
    'SCD': [],
    'MSE': [],
    'MI': [],
    'PSNR': [],
    'Qabf': [],
    'VIF': [],
    'MS-SSIM': []
}

# 遍历文件夹中的每个图像并计算质量指标
for ir_file, vis_file, fuse_file in zip(ir_files, vis_files, fuse_files):
    ir_path = os.path.join(ir_folder, ir_file)
    vis_path = os.path.join(vis_folder, vis_file)
    fuse_path = os.path.join(fuse_folder, fuse_file)
    
    # 读取图像
    ir = read_image(ir_path)
    vis = read_image(vis_path)
    fuse = read_image(fuse_path)
    # print(f"Original shapes - IR: {ir.shape}, VIS: {vis.shape}, FUSE: {fuse.shape}")
    
    # 检查 FUSE 图像的形状是否与 IR 图像一致
    if fuse.shape != ir.shape:
        # 转换 FUSE 为 NumPy 数组
        if isinstance(fuse, torch.Tensor):
            fuse = fuse.squeeze(0).numpy()  # 转换为 NumPy 数组，去掉 batch 维度

        # 使用 OpenCV 调整大小
        fuse = cv2.resize(fuse, (ir.shape[2], ir.shape[1]))  # 调整到与 IR 图像一致
        fuse = torch.tensor(fuse).unsqueeze(0)  # 转换回 PyTorch 张量，添加 batch 维度
        # print(f"Resized FUSE to {fuse.shape}")
    
    # 检查图像形状是否一致
    assert ir.shape == vis.shape == fuse.shape, f"Image shapes do not match for files: {ir_file}, {vis_file}, {fuse_file}"

    # 计算质量评估指标
    metrics = calc(vis, ir, fuse)
    
    # 保存结果
    metrics_results['filename'].append(ir_file)
    for key, value in metrics.items():
        metrics_results[key].append(value)

    print(f"Processed {ir_file}")

# 将结果保存为 Excel 文件
df = pd.DataFrame(metrics_results)

# 计算每个指标的平均值
# 选择所有数值列（排除 'filename'）
numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
average_values = df[numeric_cols].mean()

# 创建一个包含平均值的 DataFrame
average_df = pd.DataFrame(average_values).transpose()
average_df.insert(0, 'filename', 'Average')

# 将平均值行追加到原始 DataFrame
df = pd.concat([df, average_df], ignore_index=True)

# 保存到 Excel
df.to_excel(results_path, index=False)

print(f"Results with averages saved to {results_path}")

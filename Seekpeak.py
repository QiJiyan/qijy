import os
import pandas as pd
import numpy as np
from scipy.signal import find_peaks
import csv


def process_thickness_data():
    # 定义输入输出路径
    input_path = r'C:\Users\zhaon\SynologyDrive\数据\2025.08.28\Thickness'
    output_path = r'C:\Users\zhaon\SynologyDrive\数据\2025.08.28\Thickness_Data.csv'

    # 获取所有CSV文件
    csv_files = [f for f in os.listdir(input_path) if f.lower().endswith('.csv')]

    # 准备写入CSV的行数据
    output_rows = []

    for file in csv_files:
        file_path = os.path.join(input_path, file)
        try:
            # 读取数据（第二列，跳过前28行）
            df = pd.read_csv(file_path, header=None, usecols=[1], skiprows=31)
            data = df.iloc[:, 0].values

            if len(data) < 3:  # 需要至少3个数据点进行趋势判断
                continue

            # 趋势检测（线性回归）
            x = np.arange(len(data))
            slope, _ = np.polyfit(x, data, 1)

            if abs(slope) > 0.15:  # 调整阈值以适应不同数据尺度
                continue  # 存在明显趋势，跳过处理

            # 峰值检测（自动计算prominence）
            peaks, properties = find_peaks(data, prominence=(np.max(data) - np.min(data)) * 0.1)

            if len(peaks) == 0:
                continue

            # 按显著性排序并选择前20个
            sorted_idx = np.argsort(properties['prominences'])[::-1]
            selected_peaks = peaks[sorted_idx][:20]

            # 过滤负值峰值（新增）
            positive_peaks = [p for p in selected_peaks if data[p] >= 0]
            positive_peaks = positive_peaks[:20]  # 确保不超过20个

            if not positive_peaks:  # 无有效峰值时跳过
                continue

            # 构建数据行：文件名 + 峰值（每个峰值单独一列）
            row = [file] + [float(data[p]) for p in positive_peaks]
            output_rows.append(row)

        except Exception as e:
            print(f"处理文件 {file} 时发生错误: {str(e)}")
            continue

    # 写入CSV文件
    if output_rows:
        with open(output_path, 'w', newline='', encoding='utf-8-sig') as csvfile:
            writer = csv.writer(csvfile)
            # 写入标题行（文件名 + 最多20个峰值列）
            writer.writerow(['文件名'] + [f'峰值{i + 1}' for i in range(20)])
            # 填充数据行（自动对齐列数）
            for row in output_rows:
                writer.writerow(row)
        print(f"处理完成！结果已保存至：{output_path}")
    else:
        print("未找到符合条件的峰值数据")


if __name__ == "__main__":
    process_thickness_data()
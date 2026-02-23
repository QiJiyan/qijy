import pandas as pd
import numpy as np
from openpyxl import load_workbook
import os


def calculate_normal_expectation(input_path, output_path):
    # 读取输入Excel文件的所有sheet
    xls = pd.ExcelFile(input_path)

    # 创建Excel writer对象用于输出
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        for sheet_name in xls.sheet_names:
            # 读取当前sheet的数据
            df = pd.read_excel(xls, sheet_name=sheet_name)

            # 创建一个新DataFrame用于存储结果
            result_df = df.copy()

            # 处理每一列
            for col in df.columns:
                # 获取第二行开始的数据
                data = df[col].iloc[1:].dropna()

                if len(data) > 0:  # 只要有数据就处理
                    # 转换为数值类型
                    data = pd.to_numeric(data, errors='coerce').dropna()

                    if len(data) > 0:
                        # 计算正态分布下的均值
                        mean_val = np.mean(data)

                        # 创建新列，保留原始格式
                        new_col = df[col].copy()
                        new_col.iloc[1:] = np.nan  # 清空原始数据

                        # 在第二行放入计算得到的均值
                        if len(new_col) > 1:
                            new_col.iloc[1] = mean_val

                        result_df[col] = new_col

            # 将处理后的数据写入输出文件
            result_df.to_excel(writer, sheet_name=sheet_name, index=False)

            # 调整列宽
            workbook = writer.book
            worksheet = workbook[sheet_name]
            for column in worksheet.columns:
                max_length = 0
                column_letter = column[0].column_letter
                for cell in column:
                    try:
                        if len(str(cell.value)) > max_length:
                            max_length = len(str(cell.value))
                    except:
                        pass
                adjusted_width = (max_length + 2) * 1.2
                worksheet.column_dimensions[column_letter].width = adjusted_width


# 输入输出文件路径
input_file = r"C:\Users\zhaon\SynologyDrive\数据\2025.08.26\Thickness_Data.xlsx"
output_file = r"C:\Users\zhaon\SynologyDrive\数据\2025.08.26\Thickness_Data_Normal_distribution_Expectation.xlsx"

# 确保输出目录存在
os.makedirs(os.path.dirname(output_file), exist_ok=True)

# 处理Excel文件
calculate_normal_expectation(input_file, output_file)

print(f"处理完成，结果已保存到: {output_file}")
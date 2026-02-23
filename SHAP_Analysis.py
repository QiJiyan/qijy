import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
import shap

# ---------------------- 配置参数 ----------------------
input_file = r'C:\Users\zhaon\SynologyDrive\数据\2025.08.29\RDKit_1+2+3.xlsx'  # 输入文件路径
output_file = r'C:\Users\zhaon\SynologyDrive\数据\2025.08.29\RDKit_Features_SHAP.xlsx'  # 输出结果路径
plot_path = r'C:\Users\zhaon\SynologyDrive\数据\2025.08.29\SHAP_summary_plot.png'  # 摘要图保存路径
random_seed = 42  # 随机种子（保证结果可复现）

# ---------------------- 数据加载与验证 ----------------------
try:
    # 读取Excel数据（第一行为列名）
    data = pd.read_excel(input_file, header=0)

    # 打印数据概览（调试用）
    print("=" * 60)
    print(f"成功读取文件，数据形状：{data.shape}（行数, 列数）")
    print("数据列名：", data.columns.tolist())
    print("数据前5行示例：")
    print(data.head())
    print("=" * 60)

    # 检查列数是否满足最低要求（至少3列）
    if data.shape[1] < 3:
        raise ValueError(f"数据仅有{data.shape[1]}列，需要至少3列（格式要求：[样本标识, 特征1, ..., 特征N, Thickness]）")

    # 自动识别列角色（灵活适配不同数据结构）
    sample_id_col = 0  # 样本标识列索引（第1列）
    target_col = -1  # 目标变量列索引（最后一列）
    feature_cols = slice(1, target_col)  # 特征列范围：第2列到倒数第2列

    # 提取各部分数据
    sample_id = data.iloc[:, sample_id_col].astype(str)  # 样本标识转为字符串
    features = data.iloc[:, feature_cols].select_dtypes(include=np.number)  # 仅保留数值型特征
    target = data.iloc[:, target_col]

    # 检查特征是否非空
    if features.empty:
        raise ValueError("未检测到有效的数值型特征列（请确保中间列包含数值型RDKit特征）")

    # 检查目标变量是否为数值型
    if not pd.api.types.is_numeric_dtype(target):
        raise ValueError("目标变量（Thickness）必须为数值型")

except Exception as e:
    raise RuntimeError(f"数据加载或验证失败：{e}") from e

# ---------------------- 缺失值处理 ----------------------
# 填充特征缺失值（仅数值列）
features = features.fillna(features.mean(numeric_only=True))

# 填充目标变量缺失值（用均值）
target = target.fillna(target.mean())

# ---------------------- 随机森林模型训练 ----------------------
rf_model = RandomForestRegressor(
    n_estimators=200,
    max_depth=10,
    min_samples_split=5,
    random_state=random_seed,
    n_jobs=-1
)
rf_model.fit(features, target)

# ---------------------- SHAP值计算 ----------------------
explainer = shap.TreeExplainer(rf_model)
shap_values = explainer.shap_values(features)  # 计算SHAP值

# ---------------------- 提取基线值（关键修复） ----------------------
# 解决TypeError: 支持数组格式化
baseline = explainer.expected_value
if isinstance(baseline, np.ndarray):
    baseline = baseline[0]  # 若为数组（如多输出模型），取第一个元素

# ---------------------- 可视化（英文） ----------------------
plt.rcParams['font.sans-serif'] = ['Arial']  # 英文显示
plt.rcParams['axes.unicode_minus'] = False  # 正常显示负号

plt.figure(figsize=(12, 9))
shap.summary_plot(
    shap_values,
    features,
    feature_names=features.columns.tolist(),
    plot_type="dot",
    color="coolwarm",
    alpha=0.6,
    show=False
)

# 添加英文标题和标签（基线值已修复）
plt.title(
    f"SHAP Feature Importance",
    fontsize=17,
    pad=20
)
plt.xlabel("SHAP Value", fontsize=16)
plt.ylabel("Features", fontsize=16)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)

plt.tight_layout()
plt.savefig(plot_path, dpi=300, bbox_inches='tight')
plt.close()

# ---------------------- 结果导出 ----------------------
shap_df = pd.DataFrame(
    shap_values,
    columns=[f"SHAP_{col}" for col in features.columns]
)

final_results = pd.concat([
    sample_id.reset_index(drop=True),
    features.reset_index(drop=True),
    target.reset_index(drop=True).rename("Thickness"),
    shap_df.reset_index(drop=True)
], axis=1)

final_results.to_excel(output_file, index=False)

print("===== 分析完成 =====")
print(f"SHAP摘要图已保存至：{plot_path}")
print(f"SHAP结果（含原始数据）已保存至：{output_file}")
print(f"随机森林基线值（Mean Thickness Prediction）：{baseline:.4f}")
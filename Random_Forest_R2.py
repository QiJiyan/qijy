import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt

# ---------------------- 数据读取与预处理 ----------------------
file_path = r'C:\Users\zhaon\SynologyDrive\数据\2025.06.23\HT_Thickness_2.xlsx'
export_path = r'C:\Users\zhaon\SynologyDrive\数据\2025.06.23\HT_Thickness_2_R2.xlsx'

# 读取数据（假设第一行为列名，数据从第二行开始）
df = pd.read_excel(file_path, sheet_name=0, header=0)

# 分离特征和目标变量（中间列为特征，最后一列为目标）
X = df.iloc[:, 1:-1]  # 特征矩阵（第2列到倒数第2列）
y = df.iloc[:, -1]    # 目标变量（最后一列：Thickness）

# ---------------------- 划分训练集与测试集 ----------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,      # 20%作为测试集
    random_state=42     # 固定随机种子保证可复现
)

# ---------------------- 模型训练与预测 ----------------------
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)  # 训练模型

# 预测训练集和测试集
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

# ---------------------- 模型评估（R²分数） ----------------------
r2_train = r2_score(y_train, y_train_pred)
r2_test = r2_score(y_test, y_test_pred)
print(f"Training R²: {r2_train:.4f}")
print(f"Testing R²: {r2_test:.4f}")

# ---------------------- 可视化：真实值 vs 预测值（英文标签） ----------------------
plt.figure(figsize=(10, 6))

# 绘制测试集散点（橙色）
plt.scatter(y_test, y_test_pred, color='orange', alpha=0.6,
            label=f'Test Set (R²={r2_test:.4f})')

# 绘制训练集散点（蓝色）
plt.scatter(y_train, y_train_pred, color='blue', alpha=0.6,
            label=f'Training Set (R²={r2_train:.4f})')

# 绘制理想拟合线（y=x）
min_val = min(y.min(), y_train_pred.min(), y_test_pred.min())
max_val = max(y.max(), y_train_pred.max(), y_test_pred.max())
plt.plot([min_val, max_val], [min_val, max_val], 'k--', linewidth=1,
         label='Ideal Fit Line (y=x)')

# 图表装饰（英文标签）
plt.xlabel('True Thickness', fontsize=12)
plt.ylabel('Predicted Thickness', fontsize=12)
plt.title('Random Forest Regression: True vs Predicted Thickness', fontsize=14)
plt.legend(fontsize=10)
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()

# 保存图表（无中文）
plt.savefig(r'C:\Users\zhaon\SynologyDrive\数据\2025.06.23\thickness_scatter.png', dpi=300)
plt.show()

# ---------------------- 导出结果数据 ----------------------
result_data = {
    'True Thickness': np.concatenate([y_train, y_test]),
    'Predicted Thickness': np.concatenate([y_train_pred, y_test_pred]),
    'Dataset': ['Training Set'] * len(y_train) + ['Test Set'] * len(y_test)
}
result_df = pd.DataFrame(result_data)
result_df.to_excel(export_path, index=False)
print(f"Results exported to: {export_path}")
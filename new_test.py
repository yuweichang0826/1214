import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

# 1. [NumPy] 建立模擬數據：學習時數 (X) 與 考試分數 (y)
hours = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
scores = np.array([45, 51, 56, 62, 68, 73, 79, 85, 90, 96])

# 2. [Pandas] 將數據整理成表格 (DataFrame)
df = pd.DataFrame({'學習時數': hours, '考試分數': scores})
print('=== 訓練資料預覽 (前 5 筆) ===')
print(df.head())
print('-' * 30)

# 3. [Scikit-learn] 訓練線性迴歸模型
# Scikit-learn 規定特徵 (X) 必須是二維陣列，因此使用 reshape(-1, 1) 轉換形狀
X = df[['學習時數']]
y = df['考試分數']

model = LinearRegression()
model.fit(X, y)  # 開始訓練模型

# 4. 進行預測：測試讀書 6.5 小時與 12 小時的預測分數
test_hours = pd.DataFrame({'學習時數': [6.5, 12.0]})
predictions = np.clip(model.predict(test_hours), 0, 100)

for h, pred in zip(test_hours['學習時數'], predictions):
  print(f'預測學習 {h} 小時的考試分數為：{pred:.1f} 分')

# 5. [Matplotlib] 視覺化呈現結果

x_range = pd.DataFrame({'學習時數': np.linspace(1, 13, 100)})
y_line = np.clip(model.predict(x_range), 0, 100)
plt.scatter(hours, scores, color='blue', label='Actual Data')  # 實際數據點
plt.plot(
    x_range['學習時數'],
    y_line,
    color='red',
    label='Prediction Line (Max 100)',
)
plt.scatter(
    test_hours['學習時數'],
    predictions,
    color='green',
    s=100,
    marker='*',
    label='New Predictions',
)  # 新的預測點


plt.axhline(
    100, color='gray', linestyle='--', linewidth=1, label='Max Score (100)'
)  # 畫出 100 分天花板虛線
plt.title('Study Hours vs Exam Score')
plt.xlabel('Study Hours')
plt.ylabel('Score')
plt.legend()
plt.grid(True)
plt.show()  # 彈出圖表視窗
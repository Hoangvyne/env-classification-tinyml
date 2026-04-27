import numpy as np
import pandas as pd

np.random.seed(42)

data = []

for _ in range(900):
    temp = np.round(np.random.uniform(20.00, 40.00), 2)
    humi = np.round(np.random.uniform(30.00, 100.00), 2)

    # Label nhiệt độ
    if temp >= 30:
        temp_label = 1  # nóng
    else:
        temp_label = 0  # bình thường

    # Label độ ẩm
    if humi >= 75:
        humi_label = 1  # ẩm cao
    else:
        humi_label = 0  # bình thường

    data.append([temp, humi, temp_label, humi_label])
    

df = pd.DataFrame(data, columns=["temp", "humi", "temp_label", "humi_label"])

# shuffle
df = df.sample(frac=1).reset_index(drop=True)

print(df.head())
print("Temp label:\n", df["temp_label"].value_counts())
print("Humi label:\n", df["humi_label"].value_counts())

df.to_csv("dataset_2label.csv", index=False)
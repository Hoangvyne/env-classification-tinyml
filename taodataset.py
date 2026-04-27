import numpy as np
import pandas as pd

np.random.seed(42)

data = []

# ===== NORMAL =====
for _ in range(250):
    temp = np.random.randint(15, 30)
    humi = np.random.randint(30, 70)
    light = np.random.randint(500, 4096)
    data.append([temp, humi, light, 0])

# ===== FAN =====
for _ in range(250):
    temp = np.random.randint(31, 34)
    humi = np.random.randint(30, 80)
    light = np.random.randint(500, 4096)
    data.append([temp, humi, light, 1])

# ===== LIGHT =====
for _ in range(250):
    temp = np.random.randint(15, 30)
    humi = np.random.randint(30, 80)
    light = np.random.randint(0, 250)
    data.append([temp, humi, light, 2])

# ===== WARNING =====
for _ in range(250):
    temp = np.random.randint(35, 41)
    humi = np.random.randint(81, 101)
    light = np.random.randint(0, 4096)
    data.append([temp, humi, light, 3])

df = pd.DataFrame(data, columns=["temp", "humi", "light", "label"])
df = df.sample(frac=1).reset_index(drop=True)

print(df["label"].value_counts())

df.to_csv("dataset_perfect.csv", index=False)
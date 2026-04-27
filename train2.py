import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import tensorflow as tf

PREFIX = "smart_env_model"

# ===== LOAD DATA =====
data = pd.read_csv("dataset_2label.csv")

X = data[["temp", "humi"]].values
y = data[["temp_label", "humi_label"]].values  # 2 label

# ===== NORMALIZE =====
X = X / np.array([40.0, 100.0])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ===== BUILD MODEL =====
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(2,)),
    tf.keras.layers.Dense(16, activation='relu'),
    tf.keras.layers.Dense(8, activation='relu'),
    tf.keras.layers.Dense(2, activation='sigmoid')  # 2 output
])

model.compile(
    loss="binary_crossentropy",
    optimizer="adam",
    metrics=["binary_accuracy"]
)

# ===== TRAIN =====
model.fit(
    X_train, y_train,
    epochs=100,
    batch_size=16,
    validation_data=(X_test, y_test)
)

# ===== EVALUATE =====
loss, acc = model.evaluate(X_test, y_test)
print("Test Accuracy:", acc)

# ===== SAVE MODEL =====
model.save(PREFIX + ".h5")

# ===== CONVERT TFLITE =====
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]

tflite_model = converter.convert()

with open(PREFIX + ".tflite", "wb") as f:
    f.write(tflite_model)

print("TFLite model saved!")

# ===== EXPORT HEADER =====
with open(PREFIX + ".tflite", "rb") as f:
    tflite_content = f.read()

hex_lines = [
    ", ".join(f"0x{b:02x}" for b in tflite_content[i:i+12])
    for i in range(0, len(tflite_content), 12)
]

hex_array = ",\n  ".join(hex_lines)

with open(PREFIX + ".h", "w") as f:
    f.write("const unsigned char model[] = {\n  ")
    f.write(hex_array)
    f.write("\n};\n")

print("Header file generated!")

def predict_sample(temp, humidity):
    x = np.array([[temp, humidity]]) / np.array([40.0, 100.0])
    pred = model.predict(x, verbose=0)[0]

    temp_pred = 1 if pred[0] > 0.5 else 0
    humi_pred = 1 if pred[1] > 0.5 else 0

    print(f"\nInput: {temp}, {humidity}")
    print("Raw:", pred)
    print("Temp:", "HOT" if temp_pred else "NORMAL")
    print("Humidity:", "HIGH" if humi_pred else "NORMAL")

def test_boundary(model):
    test_cases = [
        (29.5, 60),
        (30.0, 60),
        (30.5, 60),
        (28, 74.5),
        (28, 75.0),
        (28, 75.5),
        (30, 80),
    ]

    for temp, humi in test_cases:
        x = np.array([[temp, humi]]) / np.array([40.0, 100.0])
        pred = model.predict(x, verbose=0)[0]

        temp_pred = 1 if pred[0] > 0.5 else 0
        humi_pred = 1 if pred[1] > 0.5 else 0

        print(f"\nInput: {temp}, {humi}")
        print("Raw:", pred)
        print("Temp Label:", temp_pred)
        print("Humi Label:", humi_pred)

if __name__ == "__main__":
    predict_sample(25, 50)
    predict_sample(33, 60)
    predict_sample(28, 85)

    test_boundary(model)
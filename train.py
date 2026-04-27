from py_compile import main
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import tensorflow as tf

PREFIX = "smart_env_model"


data = pd.read_csv("dataset_perfect.csv")


X = data[["temp", "humi", "light"]].values
y = data["label"].values


X = X / np.array([40.0, 100.0, 4095.0])  

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# BUILD MODEL

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(3,)),
    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.Dense(16, activation='relu'),
    tf.keras.layers.Dense(4, activation='softmax')
])

model.compile(
    loss="sparse_categorical_crossentropy",
    optimizer="adam",
    metrics=["accuracy"]
)
#train
model.fit(X_train, y_train, epochs=50, validation_data=(X_test, y_test))

# Đánh giá
loss, acc = model.evaluate(X_test, y_test)
print("Test Accuracy:", acc)
#lưu model
model.save(PREFIX + ".h5")
#chuyển sang tflite
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]

tflite_model = converter.convert()

with open(PREFIX + ".tflite", "wb") as f:
    f.write(tflite_model)

print("TFLite model saved!")

# Chuyển sang header file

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

#test predict

def predict_sample(temp, humidity, light):
    x = np.array([[temp, humidity, light]]) / np.array([40.0, 100.0, 4095.0])  # ✅
    pred = model.predict(x)
    label = np.argmax(pred)

    actions = ["Normal", "Fan ON", "Light ON", "Warning"]
    print(f"Input: {temp}, {humidity}, {light}")
    print("Prediction:", actions[label])

if __name__ == "__main__":
    predict_sample(25, 50, 1000)   # Normal
    predict_sample(33, 60, 1000)   # Fan ON
    predict_sample(25, 60, 100)    # Light ON
    predict_sample(36, 85, 2000)   # Warning
import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps

# ==========================
# 1. Load MNIST Dataset
# ==========================
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# ==========================
# 2. Normalize Data
# ==========================
x_train = x_train / 255.0
x_test = x_test / 255.0

# ==========================
# 3. Build Neural Network
# ==========================
model = tf.keras.Sequential([
    tf.keras.layers.Flatten(input_shape=(28, 28)),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dense(10, activation="softmax")
])

# ==========================
# 4. Compile Model
# ==========================
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# ==========================
# 5. Train Model
# ==========================
model.fit(x_train, y_train, epochs=2)

# ==========================
# 6. Test Model Accuracy
# ==========================
test_loss, test_accuracy = model.evaluate(x_test, y_test)
print(f"\nTest Accuracy: {test_accuracy:.4f}")

# ==========================
# 7. Predict Your Paint Image
# ==========================

# Load image saved from Paint
img = Image.open("digit.png").convert("L")

# Resize to 28x28 like MNIST
img = img.resize((28, 28))

# Convert black digit on white background to white digit on black background
img = ImageOps.invert(img)

# Convert image to array
img_array = np.array(img)

# Normalize 0-255 into 0-1
img_array = img_array / 255.0

# Reshape into model input format
img_array = img_array.reshape(1, 28, 28)

# Predict digit
prediction = model.predict(img_array)
predicted_digit = np.argmax(prediction)
confidence = np.max(prediction) * 100

print("\nPaint Image Prediction")
print("Predicted Digit:", predicted_digit)
print(f"Confidence: {confidence:.2f}%")

# Display processed image
plt.imshow(img_array[0], cmap="gray")
plt.title(f"Prediction: {predicted_digit} ({confidence:.2f}%)")
plt.axis("off")
plt.show()
model.save("digit_model.keras")

print("Model Saved Successfully")
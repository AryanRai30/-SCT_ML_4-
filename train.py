import cv2
import os
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense

data = []
labels = []

path = "dataset/train"

# Loop through folders (0,1,2,3)
for label in os.listdir(path):
    folder = os.path.join(path, label)

    # Skip if not a folder
    if not os.path.isdir(folder):
        continue

    for img in os.listdir(folder):

        # Only take .jpg images
        if not img.endswith(".jpg"):
            continue

        img_path = os.path.join(folder, img)

        image = cv2.imread(img_path)

        # Skip if image is not read properly
        if image is None:
            print(f"Skipped bad file: {img_path}")
            continue

        # Resize image
        image = cv2.resize(image, (64, 64))

        data.append(image)
        labels.append(int(label))


# Convert to numpy
data = np.array(data) / 255.0
labels = np.array(labels)

# One-hot encoding
labels = to_categorical(labels)

# Split data
X_train, X_test, y_train, y_test = train_test_split(data, labels, test_size=0.2)

# Build CNN model
model = Sequential()

model.add(Conv2D(32, (3,3), activation='relu', input_shape=(64,64,3)))
model.add(MaxPooling2D(2,2))

model.add(Conv2D(64, (3,3), activation='relu'))
model.add(MaxPooling2D(2,2))

model.add(Flatten())
model.add(Dense(128, activation='relu'))

# OUTPUT LAYER (4 gestures)
model.add(Dense(4, activation='softmax'))

# Compile
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Train
model.fit(X_train, y_train, epochs=10, validation_data=(X_test, y_test))

# Save model
model.save("gesture_model.h5")

print("✅ Model Trained Successfully!")
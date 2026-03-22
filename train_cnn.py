# train_cnn.py
import random
import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Conv2D, MaxPooling2D, Flatten
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split
import os

# -----------------------
# 0) Reproducibility
# -----------------------
SEED = 2025
random.seed(SEED)
np.random.seed(SEED)
import tensorflow as tf
tf.random.set_seed(SEED)

# -----------------------
# 1) Load MNIST train data
# -----------------------
train_df = pd.read_csv("train.csv")   # label, pixel0..pixel783
y_raw = train_df["label"].values
X_raw = train_df.drop(columns=["label"]).values

# -----------------------
# 2) Preprocess MNIST
# -----------------------
X = (X_raw.astype("float32")) / 255.0
y = to_categorical(y_raw, num_classes=10)

# Reshape for CNN
X_reshaped = X.reshape(-1, 28, 28, 1)

# Train-validation split
X_train, X_val, y_train, y_val = train_test_split(
    X_reshaped, y, test_size=0.1, random_state=SEED, stratify=y_raw
)

# -----------------------
# 3) Build CNN model
# -----------------------
model = Sequential([
    Conv2D(32, (5, 5), activation='relu', input_shape=(28,28,1), padding='same'),
    MaxPooling2D((2,2)),

    Conv2D(64, (3,3), activation='relu', padding='same'),
    MaxPooling2D((2,2)),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(10, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# -----------------------
# 4) Train
# -----------------------
early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=25,
    batch_size=128,
    callbacks=[early_stop],
    verbose=1
)

# -----------------------
# 5) Save CNN model
# -----------------------
os.makedirs("models", exist_ok=True)
model.save("models/cnn_model.h5")
print("CNN model saved to models/cnn_model.h5")
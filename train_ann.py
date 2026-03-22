# train_ann.py
import pandas as pd
import numpy as np
from keras.models import Sequential
from keras.layers import Dense
import os

# -----------------------
# 1) Load training data
# -----------------------
train_df = pd.read_csv("train.csv")  # label + pixels
y_raw = train_df['label']
X_raw = train_df.drop(columns=['label'])

# Normalize pixels
X = X_raw.astype('float32') / 255.0

# One-hot encode labels
y = pd.get_dummies(y_raw)

# -----------------------
# 2) Build ANN model
# -----------------------
ann = Sequential()
ann.add(Dense(600, activation='relu', input_dim=784))
ann.add(Dense(400, activation='relu'))
ann.add(Dense(200, activation='relu'))
ann.add(Dense(10, activation='softmax'))

ann.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
ann.summary()

# -----------------------
# 3) Train ANN
# -----------------------
ann.fit(
    X, y,
    batch_size=32,
    epochs=20,
    shuffle=True,
    validation_split=0.2,
    verbose=1
)

# -----------------------
# 4) Save ANN model
# -----------------------
os.makedirs("models", exist_ok=True)
ann.save("models/ann_model.h5")
print("ANN model saved to models/ann_model.h5")
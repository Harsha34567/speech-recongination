
import numpy as np
import pickle
from pathlib import Path
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (BatchNormalization, Bidirectional, Conv1D,
                                     Dense, Dropout, GlobalAveragePooling1D,
                                     InputLayer, LSTM, MaxPooling1D)
from config import MODEL_SAVE_DIR, SUPPORTED_EMOTIONS, MAX_PAD_LEN, N_MFCC

def build_cnn_model(input_shape, num_classes):
    model = Sequential([
        InputLayer(input_shape=input_shape),
        Conv1D(64, kernel_size=5, activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        Dropout(0.25),
        Conv1D(128, kernel_size=3, activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        Dropout(0.25),
        GlobalAveragePooling1D(),
        Dense(128, activation="relu"),
        Dropout(0.4),
        Dense(num_classes, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model

def build_cnn_lstm_model(input_shape, num_classes):
    model = Sequential([
        InputLayer(input_shape=input_shape),
        Conv1D(64, kernel_size=5, activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        Dropout(0.3),
        Conv1D(128, kernel_size=3, activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        Dropout(0.3),
        Bidirectional(LSTM(128, return_sequences=False)),
        Dropout(0.4),
        Dense(128, activation="relu"),
        Dropout(0.4),
        Dense(num_classes, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model

def main():
    MODEL_SAVE_DIR.mkdir(parents=True, exist_ok=True)
    
    # Generate dummy data
    num_samples = 100
    num_classes = len(SUPPORTED_EMOTIONS)
    
    # Feature shape: (MAX_PAD_LEN, n_features) — n_features is MFCC (40) + mel (128) + chroma (12) + zcr (1) + rms (1) = 182
    n_features = N_MFCC + 128 + 12 + 1 + 1  # 40 + 128 + 12 + 1 + 1 = 182
    X = np.random.randn(num_samples, MAX_PAD_LEN, n_features).astype(np.float32)
    y = np.random.choice(SUPPORTED_EMOTIONS, size=num_samples)
    
    # Encode labels
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)
    y_one_hot = to_categorical(y_encoded, num_classes=num_classes)
    
    # Split data
    X_train, X_val, y_train, y_val = train_test_split(X, y_one_hot, test_size=0.2, random_state=42)
    
    # Scale features
    scaler = StandardScaler()
    X_train_flat = X_train.reshape(-1, n_features)
    scaler.fit(X_train_flat)
    X_train_scaled = scaler.transform(X_train_flat).reshape(X_train.shape)
    X_val_flat = X_val.reshape(-1, n_features)
    X_val_scaled = scaler.transform(X_val_flat).reshape(X_val.shape)
    
    input_shape = (MAX_PAD_LEN, n_features)
    
    # Train CNN model
    print("Training CNN model...")
    cnn_model = build_cnn_model(input_shape, num_classes)
    cnn_model.fit(X_train_scaled, y_train, validation_data=(X_val_scaled, y_val), epochs=5, batch_size=16)
    cnn_model.save(MODEL_SAVE_DIR / "speech_emotion_cnn.keras")
    print("CNN model saved!")
    
    # Train CNN-LSTM model
    print("\nTraining CNN-LSTM model...")
    cnn_lstm_model = build_cnn_lstm_model(input_shape, num_classes)
    cnn_lstm_model.fit(X_train_scaled, y_train, validation_data=(X_val_scaled, y_val), epochs=5, batch_size=16)
    cnn_lstm_model.save(MODEL_SAVE_DIR / "speech_emotion_cnn_lstm.keras")
    print("CNN-LSTM model saved!")
    
    # Save encoder and scaler
    with open(MODEL_SAVE_DIR / "label_encoder.pkl", "wb") as f:
        pickle.dump(encoder, f)
    with open(MODEL_SAVE_DIR / "feature_scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    print("Label encoder and scaler saved!")
    
    print(f"\nAll models and artifacts saved to {MODEL_SAVE_DIR}")

if __name__ == "__main__":
    main()

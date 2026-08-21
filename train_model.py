"""Train the ANN fraud detector and save the artefacts used by Streamlit.

Run from this project folder:
    python train_model.py
"""

from pathlib import Path
import json
import random

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from imblearn.over_sampling import SMOTE
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import BatchNormalization, Dense, Dropout, Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import RMSprop
from tensorflow.keras.regularizers import l1_l2


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "creditcard.csv"
ARTIFACTS = ROOT / "artifacts"
RANDOM_STATE = 42


def build_model(n_features: int) -> Sequential:
    """ANN architecture based on the tuned notebook model."""
    model = Sequential(
        [
            Input(shape=(n_features,)),
            Dense(37, activation="relu", kernel_initializer="he_normal",
                  kernel_regularizer=l1_l2(l1=0.0004296403664910425, l2=0.0004296403664910425)),
            BatchNormalization(),
            Dropout(0.23007016689648802),
            Dense(27, activation="relu", kernel_initializer="he_normal",
                  kernel_regularizer=l1_l2(l1=0.001513747182776292, l2=0.001513747182776292)),
            BatchNormalization(),
            Dropout(0.39993416346948824),
            Dense(1, activation="sigmoid", kernel_initializer="glorot_uniform"),
        ]
    )
    model.compile(
        optimizer=RMSprop(learning_rate=0.00330069279804087),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.Recall(name="recall")],
    )
    return model


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    np.random.seed(RANDOM_STATE)
    random.seed(RANDOM_STATE)
    tf.keras.utils.set_random_seed(RANDOM_STATE)

    df = pd.read_csv(DATA_PATH)
    if "Class" not in df.columns:
        raise ValueError("The dataset must contain a 'Class' target column.")

    feature_columns = [column for column in df.columns if column != "Class"]
    X, y = df[feature_columns], df["Class"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.20, random_state=RANDOM_STATE, stratify=y_train
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    # Oversampling is applied only to the training set to avoid validation/test leakage.
    X_train_resampled, y_train_resampled = SMOTE(random_state=RANDOM_STATE).fit_resample(
        X_train_scaled, y_train
    )
    model = build_model(len(feature_columns))
    early_stopping = EarlyStopping(
        monitor="val_recall", mode="max", patience=5, restore_best_weights=True
    )
    model.fit(
        X_train_resampled,
        y_train_resampled,
        validation_data=(X_val_scaled, y_val),
        epochs=30,
        batch_size=32,
        callbacks=[early_stopping],
        verbose=2,
    )

    validation_probabilities = model.predict(X_val_scaled, verbose=0).ravel()
    thresholds = np.arange(0.05, 0.96, 0.01)
    threshold = float(max(thresholds, key=lambda value: f1_score(y_val, validation_probabilities >= value)))
    test_probabilities = model.predict(X_test_scaled, verbose=0).ravel()
    test_predictions = (test_probabilities >= threshold).astype(int)
    metrics = {
        "accuracy": float(accuracy_score(y_test, test_predictions)),
        "precision": float(precision_score(y_test, test_predictions, zero_division=0)),
        "recall": float(recall_score(y_test, test_predictions, zero_division=0)),
        "f1_score": float(f1_score(y_test, test_predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, test_probabilities)),
        "decision_threshold": threshold,
    }

    ARTIFACTS.mkdir(exist_ok=True)
    model.save(ARTIFACTS / "fraud_detector.keras")
    joblib.dump(scaler, ARTIFACTS / "scaler.joblib")
    metadata = {
        "feature_columns": feature_columns,
        "feature_defaults": X_train.median().to_dict(),
        "metrics": metrics,
        "training_rows": int(len(X_train)),
    }
    (ARTIFACTS / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\nSaved model artefacts to:", ARTIFACTS)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

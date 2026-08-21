# Credit Card Fraud Detection with ANN and Streamlit

This project trains an Artificial Neural Network (ANN) to classify credit-card transactions as **legitimate** or **potential fraud**. It uses the supplied `creditcard.csv` dataset and provides a Streamlit web interface for single and batch predictions.

> This application is a machine-learning demonstration. Its output should not be the sole basis for a real financial decision.

## Project workflow

```text
creditcard.csv
      |
      v
train_model.py
  - split data
  - scale features
  - balance training data with SMOTE
  - train ANN
  - choose prediction threshold
      |
      v
artifacts/ (saved model, scaler, metadata)
      |
      v
app.py (Streamlit frontend)
  - receive a manual transaction or CSV upload
  - apply saved scaler
  - use saved ANN model
  - display/download predictions
```

## Files and folders

| File / folder | Purpose |
| --- | --- |
| `creditcard.csv` | The provided training dataset. It must remain in the project folder. |
| `Credit_Card_Fraud_Detection.ipynb` | Your original exploratory notebook and ANN work. It is not changed by this implementation. |
| `train_model.py` | Loads the dataset, prepares data, trains the ANN, evaluates it, and saves the required prediction files. |
| `app.py` | The Streamlit web application. It loads the saved files and produces predictions. |
| `requirements.txt` | List of Python packages required by the project. |
| `artifacts/` | Created after training. Contains the trained ANN model and its preprocessing information. |

## Dataset used

The model is trained directly from the supplied file: `creditcard.csv`.

The dataset contains these columns:

- `Time`: time elapsed from the first transaction in the dataset.
- `V1` to `V28`: anonymized numerical transaction features.
- `Amount`: transaction amount.
- `Class`: target label (`0` = legitimate transaction, `1` = fraud).

The model uses `Time`, `V1`–`V28`, and `Amount` as input features. `Class` is used only during model training and evaluation.

## Training workflow in detail

When you run `train_model.py`, it performs the following steps:

1. Reads `creditcard.csv` from the project folder.
2. Separates the input columns from the `Class` target column.
3. Splits the data into training, validation, and test sets. The class distribution is preserved across the splits.
4. Fits a `StandardScaler` using only the training data, then uses that same scaler on validation and test data.
5. Uses SMOTE only on the training set to create more fraud examples. This helps address the dataset's severe class imbalance without leaking information into validation or testing.
6. Builds and trains the ANN. Its output layer uses a sigmoid activation, which returns a fraud probability from 0 to 1.
7. Uses validation data to select a classification threshold that maximizes F1 score. This is more appropriate than always using `0.50` for highly imbalanced fraud data.
8. Evaluates the final model using the untouched test set, reporting accuracy, precision, recall, F1 score, and ROC-AUC.
9. Saves the trained model and preprocessing data in `artifacts/`.

## Saved model artifacts

After successful training, the following files are created automatically:

| File | Purpose |
| --- | --- |
| `artifacts/fraud_detector.keras` | The trained TensorFlow/Keras ANN model. |
| `artifacts/scaler.joblib` | The fitted `StandardScaler`. The app must use this exact scaler before making predictions. |
| `artifacts/metadata.json` | Feature order, default input values, selected threshold, and evaluation metrics. |

Do not delete or rename these files after training; `app.py` needs all of them.

## Setup using Windows Command Prompt

Open **Command Prompt** (`cmd`), then move to the project directory:

```cmd
cd /d C:\Users\Mohammad\Desktop\Credit_Card_Fraud_Detection
```

### 1. Activate the virtual environment

```cmd
env\Scripts\activate.bat
```

After activation, you should see `(env)` at the beginning of the Command Prompt line.

### 2. Install the required packages

```cmd
python -m pip install -r requirements.txt
```

This installs TensorFlow, Streamlit, pandas, scikit-learn, imbalanced-learn, and the other libraries used by the project.

### 3. Train and save the model

```cmd
python train_model.py
```

Training may take some time because the CSV has many transactions. At the end, the command prints the evaluation metrics and creates the `artifacts` folder.

### 4. Start the Streamlit frontend

```cmd
streamlit run app.py
```

Command Prompt will show a local URL, usually `http://localhost:8501`. Open that address in a web browser. Keep the Command Prompt window open while using the app. Press `Ctrl+C` in that window to stop it.

## Using the frontend

The application has two tabs.

### Single transaction

1. Open the **Single transaction** tab.
2. Enter values for `Time`, `V1`–`V28`, and `Amount`.
3. Click **Analyse transaction**.
4. The app shows the fraud probability and either **Potential fraud** or **Legitimate**.

The initial field values are medians from the training data. The `V` columns are anonymized dataset features, so use the values from a dataset record when testing the model.

### Batch CSV prediction

1. Open the **Batch CSV** tab.
2. Upload a CSV containing these columns: `Time`, `V1`–`V28`, and `Amount`.
3. The `Class` column is optional and is ignored if it is present.
4. Review the generated table.
5. Click **Download predictions** to save the result CSV.

The downloaded file includes two additional columns:

- `Fraud probability`: the ANN's probability estimate.
- `Prediction`: `Potential fraud` when the probability is at or above the saved threshold; otherwise `Legitimate`.

## Retraining the model

Run the following again whenever you replace or update `creditcard.csv`:

```cmd
python train_model.py
```

This overwrites the old model, scaler, and metadata in `artifacts/`. Restart Streamlit after retraining so it loads the new model.

## Common issues

| Problem | Solution |
| --- | --- |
| `No trained model found` in the app | Run `python train_model.py` before starting Streamlit. |
| `ModuleNotFoundError` | Activate `env` and run `python -m pip install -r requirements.txt`. |
| `Dataset not found` | Confirm that `creditcard.csv` is in the same folder as `train_model.py`. |
| CSV upload error about missing columns | Ensure the uploaded file includes `Time`, every `V1`–`V28` column, and `Amount`. |
| Port 8501 is already in use | Run `streamlit run app.py --server.port 8502` and open the URL displayed in Command Prompt. |

This project gives clarity regarding model training in ANN

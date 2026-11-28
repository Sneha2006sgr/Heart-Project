# HeartCare AI

HeartCare AI is a Streamlit application that estimates whether a patient is likely to have heart disease based on 15 clinical and demographic features. The prediction is powered by a trained K-Nearest Neighbors (KNN) classifier.

> **Educational use only:** This application is not a medical device and must not be used for diagnosis or treatment decisions. Consult a qualified healthcare professional for medical advice.

## Features

- Interactive patient assessment form
- 15-model-input feature interface
- KNN-based heart disease prediction
- Class probability chart
- Submitted model input preview
- Responsive, custom Streamlit interface
- Built-in medical-use disclaimer

## Prediction Classes

| Class | Meaning |
|---|---|
| `0` | No heart disease |
| `1` | Heart disease |

## Project Files

| File | Description |
|---|---|
| `app.py` | Streamlit web application |
| `heart_project.ipynb` | Data exploration, preprocessing, model training, and evaluation notebook |
| `heart.csv` | Heart disease dataset used for training |
| `knn_heart.pkl` | Saved KNN classification model |
| `scaler.pkl` | Fitted `StandardScaler` used for numerical features |
| `columns.pkl` | Saved list of the model's 15 feature columns |

## Requirements

- Python 3.9 or newer
- Streamlit
- pandas
- joblib
- scikit-learn
- plotly
- numpy
- seaborn
- matplotlib

For a minimal application setup, install:

```bash
pip install streamlit pandas joblib scikit-learn plotly
```

The notebook also requires NumPy, Seaborn, and Matplotlib.

```bash
pip install numpy seaborn matplotlib
```

## Run the Application

From the project directory, run:

```bash
streamlit run app.py
```

Streamlit will print a local URL, usually `http://localhost:8501`.

Keep `app.py`, `knn_heart.pkl`, `scaler.pkl`, and `columns.pkl` in the same directory.

## Model Inputs

The application collects:

- Age
- Sex
- Chest pain type
- Resting blood pressure
- Cholesterol
- Fasting blood sugar above 120 mg/dL
- Resting ECG result
- Maximum heart rate
- Exercise-induced angina
- Oldpeak
- ST slope

Categorical values are converted to the 15 numeric features used during training:

- `Sex_M`
- `ChestPainType_ATA`
- `ChestPainType_NAP`
- `ChestPainType_TA`
- `RestingECG_Normal`
- `RestingECG_ST`
- `ExerciseAngina_Y`
- `ST_Slope_Flat`
- `ST_Slope_Up`

The numerical columns `Age`, `RestingBP`, `Cholesterol`, and `MaxHR` are transformed with the saved scaler before prediction.

## Dataset

`heart.csv` contains 12 source columns:

- Age
- Sex
- ChestPainType
- RestingBP
- Cholesterol
- FastingBS
- RestingECG
- MaxHR
- ExerciseAngina
- Oldpeak
- ST_Slope
- HeartDisease

The notebook removes or replaces data quality issues, converts categorical features with one-hot encoding, scales numerical features, and compares several classifiers. A five-neighbor KNN classifier is saved for use in the Streamlit application.

## Troubleshooting

If the application reports that a model file is missing, verify that all three `.pkl` files are in the project directory and that their filenames match `knn_heart.pkl`, `scaler.pkl`, and `columns.pkl`.

If the saved feature order does not match, retrain or regenerate `columns.pkl` and ensure it contains the same 15 columns expected by `app.py`.

## Live on:
<a href="https://heart-projectgit-apphjxmykscglujk4gswj6c.streamlit.app/"> View here</a>
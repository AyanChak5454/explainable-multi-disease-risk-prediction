# Multi-Disease Risk Prediction

A Streamlit website that predicts the risk of six diseases and shows which factors affected the result most.

## Run it

Windows: double-click `run.bat`. Or, in a terminal inside this folder:

    python -m pip install -r requirements.txt
    python -m streamlit run app.py

If your library versions differ from the ones used here, the app trains the models again once, after the first login.
This takes about a minute. To train by hand: `python -m src.train`

## Folders

| Path | Contents |
|---|---|
| `app.py` | Website: login, registration, prediction, factor graph |
| `src/config.py` | Conditions used for each disease |
| `src/train.py` | Trains Logistic Regression, Random Forest and XGBoost for each disease |
| `src/explain.py` | SHAP explanation |
| `data/` | One CSV per disease. `target` is 1 for disease and 0 for healthy. Blank cells are missing values |
| `models/` | 18 trained models |
| `users.db` | Created on first registration. Holds emails and hashed passwords, so do not share it |

## Data sources

| File | Dataset | Records |
|---|---|---|
| `diabetes.csv` | Pima Indians Diabetes. All patients are women aged 21 or over | 768 |
| `heart.csv` | Cleveland Heart Disease (UCI) | 303 |
| `kidney.csv` | Chronic Kidney Disease (UCI) | 400 |
| `liver.csv` | Indian Liver Patient Dataset (UCI), 13 duplicate rows removed | 570 |
| `stroke.csv` | Stroke Prediction Dataset (Kaggle, fedesoriano) | 5110 |
| `breast_cancer.csv` | Breast Cancer Wisconsin Diagnostic (UCI) | 569 |

Codes in `heart.csv`, `chest_pain`: 0 no chest pain, 1 not related to the heart, 2 atypical angina, 3 typical angina.
In this dataset, patients with no chest pain have the highest rate of heart disease, so the model treats that answer as raising the risk.

## Limits

This is an academic project, not a medical diagnosis. The datasets are small and may not represent other groups of people.
The breast cancer model needs measurements from a biopsy image.

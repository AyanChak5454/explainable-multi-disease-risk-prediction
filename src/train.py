"""Train three models for each disease. Run with: python -m src.train"""
import json

import joblib
import sklearn
import xgboost
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.config import DISEASES, MODEL_DIR
from src.data_prep import load_clean

SEED = 42
VERSIONS = {"scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__}


def build_models(disease, y):
    # Chest pain type has no natural order, so it becomes one column per type.
    categories = [name for name in DISEASES[disease]["features"] if name == "chest_pain"]
    numbers = [name for name in DISEASES[disease]["features"] if name not in categories]

    def pipeline(model):
        steps = [("numbers", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numbers)]
        if categories:
            steps.append(("categories", OneHotEncoder(handle_unknown="ignore"), categories))
        return make_pipeline(ColumnTransformer(steps), model)

    return {
        "Logistic Regression": pipeline(LogisticRegression(class_weight="balanced", max_iter=2000)),
        "Random Forest": pipeline(RandomForestClassifier(
            n_estimators=200, max_depth=6, min_samples_leaf=5, class_weight="balanced", random_state=SEED)),
        "XGBoost": pipeline(XGBClassifier(
            n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=(y == 0).sum() / (y == 1).sum(), random_state=SEED)),
    }


def train_all():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    best = {}
    for disease in DISEASES:
        X, y = load_clean(disease)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
        folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
        models = build_models(disease, y_train)
        scores = {}
        print(DISEASES[disease]["title"])
        for name, pipeline in models.items():
            scores[name] = cross_val_score(pipeline, X_train, y_train, cv=folds, scoring="roc_auc").mean()
            pipeline.fit(X_train, y_train)
            prob = pipeline.predict_proba(X_test)[:, 1]
            print(f"  {name}: cross-validated ROC-AUC {scores[name]:.3f}, "
                  f"test ROC-AUC {roc_auc_score(y_test, prob):.3f}, "
                  f"test accuracy {accuracy_score(y_test, prob >= 0.5):.3f}")
            background = X_train.fillna(X_train.median()).sample(min(100, len(X_train)), random_state=SEED)
            joblib.dump({"disease": disease, "features": list(X.columns), "pipeline": pipeline,
                         "background": background},
                        MODEL_DIR / f"{disease}__{name.lower().replace(' ', '_')}.joblib", compress=3)
        best[disease] = max(scores, key=scores.get)
        print(f"  Best: {best[disease]}")

    (MODEL_DIR / "best_models.json").write_text(json.dumps(best, indent=2))
    (MODEL_DIR / "versions.json").write_text(json.dumps(VERSIONS, indent=2))


def models_ready():
    """Saved models only load reliably with the library versions that created them."""
    path = MODEL_DIR / "versions.json"
    return path.exists() and json.loads(path.read_text()) == VERSIONS


if __name__ == "__main__":
    train_all()

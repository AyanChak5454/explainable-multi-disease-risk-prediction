"""SHAP explanations. Every SHAP value is a change in the risk score (0 to 1)."""
import pandas as pd
import shap

from src.config import DISEASES


def make_explainer(bundle):
    names, pipeline = bundle["features"], bundle["pipeline"]

    def risk(data):
        return pipeline.predict_proba(pd.DataFrame(data, columns=names))[:, 1]

    return shap.ExactExplainer(risk, shap.maskers.Independent(bundle["background"], max_samples=100))


def explain(bundle, X, explainer):
    result = explainer(X)
    features = DISEASES[bundle["disease"]]["features"]
    result.feature_names = [features[name]["label"] for name in bundle["features"]]
    return result


def top_factors(expl, k=5):
    """The k features with the largest effect on one prediction."""
    order = abs(expl.values).argsort()[::-1][:k]
    return [{"feature": expl.feature_names[i], "value": float(expl.data[i]), "shap": float(expl.values[i]),
             "effect": "raises risk" if expl.values[i] > 0 else "lowers risk"} for i in order]

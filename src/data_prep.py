"""Load the cleaned CSV of one disease."""
import pandas as pd

from src.config import DATA_DIR, DISEASES


def load_clean(disease):
    """Return the features X and the target y (1 = has the disease).

    Blank cells stay blank here. Each model pipeline fills them with the training median.
    """
    df = pd.read_csv(DATA_DIR / f"{disease}.csv")
    X = df[list(DISEASES[disease]["features"])].astype(float)
    return X, df["target"].astype(int)

import numpy as np
import pandas as pd
from numerai_tools.scoring import neutralize

def neutralize_per_era(predictions, X, eras, proportion):
    """Neutralizes predictions against X within each era; returns a numpy array."""
    preds = pd.DataFrame({"prediction": np.asarray(predictions, dtype=np.float64)})
    feats = pd.DataFrame(X)
    eras = np.asarray(eras)
    out = np.empty(len(preds))
    for era in np.unique(eras):
        idx = np.flatnonzero(eras == era)
        out[idx] = neutralize(preds.iloc[idx], feats.iloc[idx], proportion)["prediction"].to_numpy()
    return out

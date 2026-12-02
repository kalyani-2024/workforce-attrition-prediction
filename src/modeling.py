"""Model factory and SHAP helpers shared by training, scoring and the benchmark."""
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from config import RANDOM_STATE

MODEL_NAMES = ["logistic_regression", "random_forest", "xgboost"]
STRATEGIES = ["none", "class_weight", "smote"]

PARAM_GRIDS = {
    "logistic_regression": {"model__C": [0.01, 0.1, 1.0, 10.0]},
    "random_forest": {"model__max_depth": [4, 8, None], "model__min_samples_leaf": [1, 5]},
    "xgboost": {"model__max_depth": [2, 3, 4], "model__learning_rate": [0.03, 0.1],
                "model__n_estimators": [200, 400]},
}


def make_preprocessor(numeric, categorical, scale: bool) -> ColumnTransformer:
    num = StandardScaler() if scale else "passthrough"
    return ColumnTransformer([
        ("num", num, numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
    ])


def make_pipeline(model_name: str, strategy: str, numeric, categorical, pos_weight: float) -> Pipeline:
    balanced = strategy == "class_weight"
    if model_name == "logistic_regression":
        model = LogisticRegression(max_iter=5000, class_weight="balanced" if balanced else None)
    elif model_name == "random_forest":
        model = RandomForestClassifier(n_estimators=400, n_jobs=-1, random_state=RANDOM_STATE,
                                       class_weight="balanced_subsample" if balanced else None)
    elif model_name == "xgboost":
        model = XGBClassifier(subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
                              n_jobs=-1, random_state=RANDOM_STATE,
                              scale_pos_weight=pos_weight if balanced else 1.0)
    else:
        raise ValueError(model_name)
    steps = [("prep", make_preprocessor(numeric, categorical, scale=model_name == "logistic_regression"))]
    if strategy == "smote":
        steps.append(("smote", SMOTE(random_state=RANDOM_STATE)))
    steps.append(("model", model))
    return Pipeline(steps)


def _transformed_to_source(pipe: Pipeline, numeric, categorical) -> list[str]:
    """Map each transformed column back to the source feature it came from."""
    enc = pipe.named_steps["prep"].named_transformers_["cat"]
    src = list(numeric)
    for col, cats in zip(categorical, enc.categories_):
        src += [col] * len(cats)
    return src


def shap_by_feature(pipe: Pipeline, X_background: pd.DataFrame, X: pd.DataFrame,
                    numeric, categorical) -> pd.DataFrame:
    """SHAP values (log-odds / margin units) for X, one column per source feature.

    One-hot columns are summed back to their original categorical feature; SHAP values
    are additive, so the sum is exactly that feature's contribution.
    """
    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    Xt = prep.transform(X)
    if isinstance(model, LogisticRegression):
        bg = prep.transform(X_background)
        explainer = shap.LinearExplainer(model, bg)
        values = explainer.shap_values(Xt)
    else:
        explainer = shap.TreeExplainer(model)
        values = explainer.shap_values(Xt)
        if isinstance(values, list):          # older shap: list per class
            values = values[1]
        elif np.ndim(values) == 3:            # newer shap: (n, features, classes)
            values = values[:, :, 1]
    src = _transformed_to_source(pipe, numeric, categorical)
    df = pd.DataFrame(values, columns=src, index=X.index)
    return df.T.groupby(level=0).sum().T[list(numeric) + list(categorical)]

from __future__ import annotations

from typing import Any
import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import OneClassSVM
from sklearn.tree import DecisionTreeClassifier


class KMeansAnomalyModel:
    """Distance-to-centroid anomaly detector fitted on normal-only data."""

    def __init__(
        self,
        n_clusters: int = 11,
        distance_quantile: float = 0.98,
        random_state: int = 42,
        n_init: int = 10,
        max_iter: int = 300,
    ) -> None:
        self.n_clusters = n_clusters
        self.distance_quantile = distance_quantile
        self.random_state = random_state
        self.n_init = n_init
        self.max_iter = max_iter
        self.model_: KMeans | None = None
        self.threshold_: float | None = None

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        return {
            "n_clusters": self.n_clusters,
            "distance_quantile": self.distance_quantile,
            "random_state": self.random_state,
            "n_init": self.n_init,
            "max_iter": self.max_iter,
        }

    def set_params(self, **params) -> "KMeansAnomalyModel":
        for key, value in params.items():
            setattr(self, key, value)
        return self

    def fit(self, X, y=None) -> "KMeansAnomalyModel":
        self.model_ = KMeans(
            n_clusters=max(int(self.n_clusters), 1),
            random_state=self.random_state,
            n_init=max(int(self.n_init), 1),
            max_iter=max(int(self.max_iter), 10),
        )
        self.model_.fit(X)
        distances = self._min_distances(X)
        q = min(max(float(self.distance_quantile), 0.50), 0.999)
        self.threshold_ = float(np.quantile(distances, q))
        return self

    def _min_distances(self, X) -> np.ndarray:
        if self.model_ is None:
            raise ValueError("KMeansAnomalyModel is not fitted.")
        distances = self.model_.transform(X)
        return np.min(distances, axis=1)

    def predict(self, X) -> np.ndarray:
        distances = self._min_distances(X)
        threshold = float(self.threshold_ or 0.0)
        return np.where(distances > threshold, -1, 1)

    def score_samples(self, X) -> np.ndarray:
        distances = self._min_distances(X)
        threshold = float(self.threshold_ or 0.0)
        return threshold - distances


def make_tf_dense_model(meta):
    # Module-level function so model artifacts can be pickled by joblib.
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import Dense, Dropout, Input
    from tensorflow.keras.optimizers import Adam

    model = Sequential(
        [
            Input(shape=(meta["n_features_in_"],)),
            Dense(256, activation="relu"),
            Dropout(0.2),
            Dense(128, activation="relu"),
            Dropout(0.2),
            Dense(meta["n_classes_"], activation="softmax"),
        ]
    )
    model.compile(optimizer=Adam(learning_rate=0.001), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def make_tf_lstm_model(meta):
    # LSTM model on tabular input by reshaping features to a single timestep sequence.
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import Dense, Dropout, Input, LSTM, Reshape
    from tensorflow.keras.optimizers import Adam

    model = Sequential(
        [
            Input(shape=(meta["n_features_in_"],)),
            Reshape((1, meta["n_features_in_"])),
            LSTM(96),
            Dropout(0.25),
            Dense(64, activation="relu"),
            Dense(meta["n_classes_"], activation="softmax"),
        ]
    )
    model.compile(optimizer=Adam(learning_rate=0.001), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def build_model_groups(
    random_state: int = 42,
    tf_epochs: int = 40,
    tf_batch_size: int = 64,
) -> dict[str, dict[str, Any]]:
    supervised_models: dict[str, Any] = {
        "random_forest": RandomForestClassifier(
            n_estimators=300, random_state=random_state, class_weight="balanced_subsample"
        ),
        "decision_tree": DecisionTreeClassifier(random_state=random_state, class_weight="balanced"),
        "knn": KNeighborsClassifier(
            n_neighbors=11,
            weights="distance",
            metric="minkowski",
            p=2,
        ),
    }

    neural_models: dict[str, Any] = {
        "mlp_classifier": MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            max_iter=300,
            random_state=random_state,
            early_stopping=True,
        ),
    }

    try:
        from xgboost import XGBClassifier

        supervised_models["xgboost"] = XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=random_state,
        )
    except Exception:
        pass

    try:
        from catboost import CatBoostClassifier

        supervised_models["catboost"] = CatBoostClassifier(
            iterations=400,
            learning_rate=0.05,
            depth=6,
            random_seed=random_state,
            verbose=False,
        )
    except Exception:
        pass

    try:
        from scikeras.wrappers import KerasClassifier

        neural_models["tensorflow_dense"] = KerasClassifier(
            model=make_tf_dense_model,
            epochs=tf_epochs,
            batch_size=tf_batch_size,
            verbose=0,
            random_state=random_state,
        )
        neural_models["tensorflow_lstm"] = KerasClassifier(
            model=make_tf_lstm_model,
            epochs=tf_epochs,
            batch_size=tf_batch_size,
            verbose=0,
            random_state=random_state,
        )
    except Exception:
        pass

    return {
        "supervised": supervised_models,
        "neural_network": neural_models,
    }


def list_supported_unsupervised_models() -> list[str]:
    return ["isolation_forest", "one_class_svm", "kmeans"]


def build_trainable_models(
    random_state: int = 42,
    tf_epochs: int = 40,
    tf_batch_size: int = 64,
    custom_params: dict[str, dict[str, Any]] | None = None,
) -> dict[str, tuple[str, Any]]:
    groups = build_model_groups(random_state, tf_epochs=tf_epochs, tf_batch_size=tf_batch_size)
    flattened: dict[str, tuple[str, Any]] = {}
    for group_name, models in groups.items():
        for model_name, model in models.items():
            if custom_params and model_name in custom_params:
                params = custom_params.get(model_name, {}) or {}
                try:
                    model.set_params(**params)
                except Exception as exc:
                    raise ValueError(f"Invalid manual params for {model_name}: {exc}") from exc
            flattened[model_name] = (group_name, model)
    return flattened


def build_unsupervised_model(
    model_name: str = "isolation_forest",
    random_state: int = 42,
    custom_params: dict[str, Any] | None = None,
) -> Any:
    if model_name == "isolation_forest":
        params: dict[str, Any] = {
            "n_estimators": 300,
            "contamination": "auto",
            "random_state": random_state,
        }
    elif model_name == "one_class_svm":
        params = {
            "kernel": "rbf",
            "nu": 0.03,
            "gamma": "scale",
        }
    elif model_name == "kmeans":
        params = {
            "n_clusters": 11,
            "distance_quantile": 0.98,
            "random_state": random_state,
            "n_init": 10,
            "max_iter": 300,
        }
    else:
        raise ValueError(f"Unsupported unsupervised model: {model_name}")

    if custom_params:
        params.update({k: v for k, v in custom_params.items() if v is not None})

    if model_name == "isolation_forest":
        return IsolationForest(**params)
    if model_name == "kmeans":
        return KMeansAnomalyModel(**params)
    return OneClassSVM(**params)

"""Small offline checks for the two classroom kernels. No user files required."""

import sys
import tempfile
from pathlib import Path


def check_onia():
    import cv2
    import datasets
    import evaluate
    import fasttext
    import lightning
    import matplotlib
    import numpy as np
    import pandas as pd
    import plotly
    import pytorch_lightning
    import seaborn
    import skimage
    import tensorboard
    import torch
    import torchmetrics
    import torchvision
    from catboost import CatBoostClassifier
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier

    x = pd.DataFrame({"n": np.arange(20, dtype="float32")})
    y = (x["n"] >= 10).astype("int32")
    models = [
        XGBClassifier(n_estimators=4, max_depth=2, n_jobs=1),
        LGBMClassifier(n_estimators=4, min_child_samples=1, n_jobs=1, verbosity=-1),
        CatBoostClassifier(
            iterations=4, thread_count=1, allow_writing_files=False, verbose=False
        ),
    ]
    for model in models:
        model.fit(x, y)
        predictions = model.predict(x)
        if np.mean(predictions == y.to_numpy()) < 0.8:
            raise RuntimeError(f"Unexpected result from {type(model).__name__}")

    with tempfile.TemporaryDirectory() as tmp:
        text = Path(tmp) / "corpus.txt"
        text.write_text("model features target labels\n" * 50)
        vectors = fasttext.train_unsupervised(str(text), dim=5, thread=1, verbose=0)
        if vectors.get_word_vector("model").shape != (5,):
            raise RuntimeError("fastText did not train")
        text.write_text("__label__tea green leaves\n__label__drink orange juice\n" * 50)
        model = fasttext.train_supervised(
            str(text), epoch=6, verbose=0, thread=1, dim=10, seed=42
        )
        labels, scores = model.predict("green leaves")
        if not labels or not np.isfinite(scores).all():
            raise RuntimeError("fastText classification failed")
    print("ONIA imports, three classifiers and fastText training passed")


def check_autoviz():
    import numpy as np
    import pandas as pd
    from autoviz.AutoViz_Class import AutoViz_Class
    from xgboost import XGBClassifier

    rng = np.random.default_rng(2027)
    frame = pd.DataFrame({
        "age": rng.integers(10, 18, size=100),
        "temperature": rng.normal(22, 4, size=100),
        "time": rng.uniform(1, 8, size=100),
        "zone": rng.choice(list("ABCD"), size=100),
    })
    with tempfile.TemporaryDirectory() as tmp:
        result = AutoViz_Class().AutoViz(
            "", dfte=frame, verbose=2, chart_format="png", save_plot_dir=tmp
        )
        if len(result) != len(frame) or not any(Path(tmp).rglob("*.png")):
            raise RuntimeError("AutoViz did not generate charts")

    x = frame[["age", "temperature", "time"]].to_numpy(dtype="float32")
    y = (x[:, 2] > 5).astype("int32")
    model = XGBClassifier(n_jobs=1, n_estimators=5, max_depth=2)
    model.fit(x, y)
    if np.mean(model.predict(x) == y) < 0.9:
        raise RuntimeError("AutoViz kernel classification failed")
    print("AutoViz charts and XGBoost training passed")


if __name__ == "__main__":
    {"onia": check_onia, "autoviz": check_autoviz}[sys.argv[1]]()

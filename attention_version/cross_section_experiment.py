import numpy as np
import pandas as pd

from benchmark.model import StiefelFactorModel
from .cross_section_model import ResidualAttentionTrainer, normalize
from .data import OUTPUT, cosine, returns, splits
from .export import anchor
from .tokens import windows


DEST = OUTPUT / "cross_section"


def run():
    raw, target = returns()
    history = windows(raw)
    trainer = ResidualAttentionTrainer()
    equal = ResidualAttentionTrainer(weekly=0.0, monthly=0.0)
    reference = StiefelFactorModel(*anchor("full", np.arange(50)))
    model = trainer.fit(raw, reference)
    DEST.mkdir(parents=True, exist_ok=True)
    export_error = model.save(DEST / "submission.csv")
    folds = []
    pooled = {
        name: np.full_like(target, np.nan, dtype=np.float64)
        for name in ("V1", "equal", "cross_section")
    }
    for fold, train, test in splits():
        prior = StiefelFactorModel(*anchor(fold, train))
        sample = raw[:, train]
        models = {
            "V1": prior,
            "equal": equal.fit(sample, prior),
            "cross_section": trainer.fit(sample, prior),
        }
        row = {"fold": fold}
        for name, fitted in models.items():
            if name != "V1":
                fitted.save(DEST / name / f"fold_{fold}.csv")
            vector = normalize(fitted.direction)
            prediction = history[:, test] @ vector
            pooled[name][:, test] = prediction
            row[name] = cosine(prediction, target[:, test]).mean()
        folds.append(row)
        print(fold, row, flush=True)

    scores = pd.DataFrame(folds)
    scores.to_csv(DEST / "folds.csv", index=False)
    result = {
        name: cosine(prediction, target).mean()
        for name, prediction in pooled.items()
    }
    pd.Series(result, name="pooled_oof_cosine").to_csv(
        DEST / "pooled_oof.csv", header=True
    )
    np.testing.assert_allclose(
        normalize(model.direction),
        trainer.fit_direction(raw),
        atol=2e-12,
        rtol=0,
    )
    print("全量训练余弦", cosine(model.predict(history), target).mean())
    print("导出矩阵正交误差", export_error)
    print("五折拼接余弦", result)


if __name__ == "__main__":
    run()

import pandas as pd

from benchmark.benchmark import StiefelTrainer, load_raw, make_samples
from .data import OUTPUT, cosine, splits


def run():
    OUTPUT.mkdir(exist_ok=True)
    x, y = load_raw()
    runs = []
    daily = {}
    for fold, train, test in splits():
        X, target = make_samples(x.iloc[train], y.iloc[train])
        model, records = StiefelTrainer().fit(X, target, len(train))
        model.save(OUTPUT / "V1" / f"fold_{fold}.csv")
        records.insert(0, "fold", fold)
        runs.append(records.drop(columns="steps").rename(columns={"best_step": "step"}))
        holdout, actual = make_samples(x.iloc[test], y.iloc[test])
        daily[fold] = cosine(model.predict(holdout).reshape(-1, len(test)), actual.reshape(-1, len(test)))
        print(fold, records.score.max(), daily[fold].mean(), flush=True)
    pd.concat(runs, ignore_index=True).to_csv(OUTPUT / "v1_runs.csv", index=False)
    pd.DataFrame(daily, index=range(250, 754)).to_csv(OUTPUT / "v1_daily.csv", index_label="day")


if __name__ == "__main__":
    run()

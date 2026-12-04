from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from datasets import load_dataset
from sklearn.model_selection import train_test_split

with open("params.yaml") as f:
    p = yaml.safe_load(f)["data"]
ds = load_dataset("tblard/allocine")


def to_df(split):
    df = ds[split].to_pandas().rename(columns={"review": "text"})
    return df[["text", "label"]]


out = Path("data")
(out / "lots").mkdir(parents=True, exist_ok=True)
to_df("test").to_parquet(out / "test_fixe.parquet", index=False)
to_df("validation").to_parquet(out / "reserve.parquet", index=False)

train = to_df("train").sample(frac=1, random_state=p["seed"]).reset_index(drop=True)
for k, idx in enumerate(np.array_split(np.arange(len(train)), p["n_lots"]), start=1):
    lot = train.iloc[idx]
    tr, ho = train_test_split(
        lot, test_size=p["holdout_ratio"], stratify=lot["label"], random_state=p["seed"]
    )
    df = pd.concat([tr.assign(part="train"), ho.assign(part="holdout")])
    df.assign(lot_id=k).to_parquet(out / "lots" / f"lot_{k:02d}.parquet", index=False)

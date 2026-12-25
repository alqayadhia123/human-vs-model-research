import json, numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import spearmanr
W = Path("/kaggle/working"); A = W / "dal_artifacts"
GEN = [f"G{i}" for i in range(1, 10)]; COLS = ["row_id", "synthetic"] + GEN

sample = pd.read_csv(next(p for p in Path("/kaggle/input").rglob("sample_submission*.csv")))
f = next((p for p in [A / "submission_v03.csv", W / "submission_v03.csv"] if p.exists()), None)
assert f, "submission_v03.csv ط؛ظٹط± ظ…ظˆط¬ظˆط¯: ط´ط؛ظ‘ظ„ ط®ظ„ط§ظٹط§ DAL-03 ط£ظˆظ„ط§ظ‹"
v3 = pd.read_csv(f)

print("shape:", v3.shape, "| sample:", sample.shape)
print("columns equal:", list(v3.columns) == COLS == list(sample.columns))
print("row_id same set/unique/order:", set(v3.row_id.astype(str)) == set(sample.row_id.astype(str)), v3.row_id.is_unique,
      bool((v3.row_id.astype(str).values == sample.row_id.astype(str).values).all()))
Z = v3[COLS[1:]].to_numpy(float)
print("NaN/inf:", int(np.isnan(Z).sum()), int(np.isinf(Z).sum()), "| range:", Z.min().round(4), Z.max().round(4))
print("unique synthetic:", v3.synthetic.nunique(), "| unique per G:", v3[GEN].nunique().to_dict())

M = []
for p in Path("/kaggle/input").rglob("*.csv"):
    if "sample_submission" in p.name.lower() or "dal_artifacts" in str(p): continue
    h = [c.lower() for c in pd.read_csv(p, nrows=0).columns]
    if "row_id" in h and "label" not in h:
        d = pd.read_csv(p, usecols=["row_id"], dtype={"row_id": str}); d["table"] = p.stem; M.append(d)
M = pd.concat(M, ignore_index=True)
x = v3.assign(row_id=v3.row_id.astype(str)).merge(M, on="row_id", how="left")
print("rows without table:", int(x.table.isna().sum()))
s = x.groupby("table")[COLS[1:]].std(ddof=0)
print("flat synthetic tables:", s.index[s["synthetic"] < 1e-9].tolist())
print("flat cell share:", round(float((s < 1e-9).to_numpy().mean()), 4))

mj = A / "metrics_v03.json"
print(json.dumps(json.loads(mj.read_text()), indent=2) if mj.exists() else "metrics_v03.json ط؛ظٹط± ظ…ظˆط¬ظˆط¯")
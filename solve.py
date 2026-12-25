# ===== ط¥طµظ„ط§ط­ ط§ظ„ط¬ط¯ط§ظˆظ„ ط§ظ„ظ…ط³ط·ط­ط© ظپظٹ ط§ظ„طھط³ظ„ظٹظ… ط§ظ„ط£طµظ„ظٹ ط¨طھظ†ط¨ط¤ط§طھ DAL-03 (ظ„ط§ ظٹظƒطھط¨ ظپظˆظ‚ submission.csv) =====
import numpy as np, pandas as pd
from pathlib import Path
W = Path("/kaggle/working"); A = W / "dal_artifacts"
GEN = [f"G{i}" for i in range(1, 10)]

src = next((p for p in [W / "submission.csv", *sorted(Path("/kaggle/input").rglob("submission*.csv"))]
            if p.exists() and "sample_submission" not in p.name.lower()), None)
print("base submission:", src)
if src is None:
    print("ظ„ط§ ظٹظˆط¬ط¯ submission ط£طµظ„ظٹ: ط§ط³طھط¹ظ…ظ„ submission_v03.csv ظ…ط¨ط§ط´ط±ط©")
else:
    sub = pd.read_csv(src)
    fb = pd.read_csv(A / "test_pred_pooled.csv", dtype={"row_id": str})
    tmap = dict(zip(M.row_id.astype(str), M.table))

    def flat_mask(df, col, tol=1e-9, tie_thr=0.5):
        g = df.groupby("table")[col]
        return (g.std().fillna(0) < tol) | ((1 - g.nunique() / g.size()) > tie_thr)

    s = sub.copy(); s["row_id"] = s["row_id"].astype(str); s["table"] = s["row_id"].map(tmap)
    f_ = fb.drop_duplicates("row_id").set_index("row_id").reindex(s["row_id"]).reset_index(drop=True)
    rows = []
    for c in ["synthetic", *GEN]:
        fm = flat_mask(s, c)
        tmp = f_[[c]].copy(); tmp["table"] = s["table"].to_numpy()
        fbf = flat_mask(tmp, c)
        for t in fm[fm].index:
            idx = (s["table"] == t).to_numpy()
            ok = (t in fbf.index) and (not fbf[t]) and f_.loc[idx, c].notna().all()
            if ok: s.loc[idx, c] = f_.loc[idx, c].to_numpy()
            rows.append({"column": c, "table": t, "n": int(idx.sum()), "repaired": bool(ok)})
    rep = pd.DataFrame(rows)
    print(rep.groupby(["column", "repaired"]).size().unstack(fill_value=0) if len(rep) else "ظ„ط§ طھظˆط¬ط¯ ط¬ط¯ط§ظˆظ„ ظ…ط³ط·ط­ط©")
    out = s.drop(columns="table")[list(sub.columns)]
    sample = pd.read_csv(next(p for p in Path("/kaggle/input").rglob("sample_submission*.csv")))
    assert list(out.columns) == list(sample.columns) and len(out) == len(sample)
    assert set(out.row_id) == set(sample.row_id) and np.isfinite(out.iloc[:, 1:].to_numpy(float)).all()
    out.to_csv(W / "submission_v05_repaired.csv", index=False)
    print("saved submission_v05_repaired.csv", out.shape)
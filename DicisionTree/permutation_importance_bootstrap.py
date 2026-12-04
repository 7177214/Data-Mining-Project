# -*- coding: utf-8 -*-
"""
Billboard 年終 Hot 100（2011-2020）熱門歌曲分類
Permutation Importance + Bootstrap CI

在不動既有腳本的前提下，新增：
  - Permutation Importance：對測試集每個特徵打亂後，量測 macro-F1 / ROC-AUC 的下降量
  - Bootstrap CI：對測試集做 (分層) bootstrap 重抽樣，重複計算 permutation importance，
    取 2.5% / 97.5% 百分位數作為 95% 信賴區間

模型：沿用 decision_tree_analysis.py 的流程
  - 1000 筆，year+label 20 層分層 70/30 (seed=42)
  - 5-fold CV 以 macro-F1 選 max_depth
  - 測試集只評估一次
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sklearn.tree import DecisionTreeClassifier  # noqa: E402
from sklearn.model_selection import (  # noqa: E402
    train_test_split,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.metrics import (  # noqa: E402
    f1_score,
    roc_auc_score,
)
from sklearn.inspection import permutation_importance  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent
_DATA_CANDIDATES = [
    HERE.parent / "Billboard-Year-End-Top-Songs" / "spotify_complete.csv",
    HERE.parents[2] / "Billboard-Year-End-Top-Songs" / "spotify_complete.csv",
]
DATA = next((p for p in _DATA_CANDIDATES if p.exists()), _DATA_CANDIDATES[0])
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
REPORT = HERE / "results_permutation_importance.txt"

SEED = 42
YEARS = range(2011, 2021)
TOP_CUT = 20

FEATURES = [
    "danceability",
    "energy",
    "key",
    "loudness",
    "mode",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
    "duration",
]

N_BOOTSTRAP = 300
N_PERM_REPEATS = 30

lines = []


def log(msg=""):
    print(msg)
    lines.append(str(msg))


# ---------------------------------------------------------------- 1. 讀取資料
df = pd.read_csv(DATA, encoding="latin-1")
df = df[df["year"].isin(YEARS)].copy()
df["label"] = (df["rank"] <= TOP_CUT).astype(int)
df["strata"] = df["year"].astype(int).astype(str) + "_" + df["label"].astype(str)

X = df[FEATURES]
y = df["label"]

log("=" * 74)
log("Permutation Importance + Bootstrap CI（Billboard 2011-2020）")
log("=" * 74)
log(f"總筆數            : {len(df)}")
log(f"使用特徵（{len(FEATURES)} 個）: {', '.join(FEATURES)}")
log("")

# ------------------------------------------- 2. 分層隨機切分 70/30 (seed=42)
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.3, random_state=SEED, stratify=df["strata"]
)
log("-" * 74)
log("Stratified Random Split（year + label 共 20 層，random_state=42）")
log("-" * 74)
log(f"training data : {len(X_tr)} 筆")
log(f"test data     : {len(X_te)} 筆")
log("")

# ------------------------- 3. 5-fold CV 選擇 max_depth（只用 training data）
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
depths = range(1, 11)
cv_rows = []
for d in depths:
    model = DecisionTreeClassifier(max_depth=d, random_state=SEED)
    f1m = cross_val_score(model, X_tr, y_tr, cv=cv, scoring="f1_macro")
    model.fit(X_tr, y_tr)
    cv_rows.append({"depth": d, "f1": f1m.mean()})
best = max(cv_rows, key=lambda r: (round(r["f1"], 6), -r["depth"]))
best_depth = best["depth"]
log(f"選定 max_depth = {best_depth}（CV macro-F1 = {best['f1']:.4f}）")
log("")

model = DecisionTreeClassifier(max_depth=best_depth, random_state=SEED)
model.fit(X_tr, y_tr)

# ---------------------------------------------------------------- 4. 評分函式
def score_macro_f1(m, X, y):
    pred = m.predict(X)
    return f1_score(y, pred, average="macro", zero_division=0)


def score_roc_auc(m, X, y):
    proba = m.predict_proba(X)[:, 1]
    return roc_auc_score(y, proba)


METRICS = {
    "macro-F1": score_macro_f1,
    "ROC-AUC": score_roc_auc,
}

# ---------------------------------------------------------------- 5. sklearn permutation_importance（參考點估計）
log("=" * 74)
log("A. sklearn permutation_importance（測試集，n_repeats=%d）" % N_PERM_REPEATS)
log("=" * 74)
sk_results = {}
for metric_name, scorer in METRICS.items():
    res = permutation_importance(
        model, X_te, y_te, scoring=lambda est, X, y, s=scorer: s(est, X, y),
        n_repeats=N_PERM_REPEATS, random_state=SEED, n_jobs=1,
    )
    sk_results[metric_name] = res
    order = np.argsort(res.importances_mean)[::-1]
    log(f"\n--- {metric_name} ---")
    log(f"{'feature':<18}{'mean':>10}{'std':>10}")
    for i in order:
        log(f"{FEATURES[i]:<18}{res.importances_mean[i]:>10.4f}{res.importances_std[i]:>10.4f}")
    log("")

# ---------------------------------------------------------------- 6. Bootstrap CI for Permutation Importance
log("=" * 74)
log("B. Bootstrap CI for Permutation Importance（n_bootstrap=%d，分層重抽樣）" % N_BOOTSTRAP)
log("=" * 74)

rng = np.random.default_rng(SEED)
n_test = len(X_te)
X_te_reset = X_te.reset_index(drop=True)
y_te_arr = np.asarray(y_te).ravel()
y_te_reset = pd.Series(y_te_arr)

classes = np.unique(y_te_arr)


def stratified_bootstrap_indices(y, rng):
    idx = []
    for c in classes:
        cls_idx = np.where(y == c)[0]
        idx.append(rng.choice(cls_idx, size=len(cls_idx), replace=True))
    return np.concatenate(idx)


bootstrap_results = {}  # metric -> (n_bootstrap, n_features) array
baseline_dists = {}
for metric_name, scorer in METRICS.items():
    imp = np.zeros((N_BOOTSTRAP, len(FEATURES)))
    base_dist = np.zeros(N_BOOTSTRAP)
    for b in range(N_BOOTSTRAP):
        idx = stratified_bootstrap_indices(y_te_arr, rng)
        Xb = X_te_reset.iloc[idx].reset_index(drop=True)
        yb = y_te_reset.iloc[idx].reset_index(drop=True)
        base = scorer(model, Xb, yb)
        base_dist[b] = base
        for j, feat in enumerate(FEATURES):
            Xp = Xb.copy()
            Xp[feat] = rng.permutation(Xb[feat].to_numpy())
            perm_score = scorer(model, Xp, yb)
            imp[b, j] = base - perm_score
    bootstrap_results[metric_name] = imp
    baseline_dists[metric_name] = base_dist
    log(f"\n--- {metric_name} ---")
    log(f"{'feature':<18}{'mean':>10}{'std':>10}{'CI2.5%':>10}{'CI97.5%':>11}")
    order = np.argsort(imp.mean(axis=0))[::-1]
    for i in order:
        ci_lo = np.percentile(imp[:, i], 2.5)
        ci_hi = np.percentile(imp[:, i], 97.5)
        log(f"{FEATURES[i]:<18}{imp[:, i].mean():>10.4f}{imp[:, i].std():>10.4f}"
            f"{ci_lo:>10.4f}{ci_hi:>11.4f}")
    log(f"baseline {metric_name}: mean={base_dist.mean():.4f} std={base_dist.std():.4f}")
    log("")

# ---------------------------------------------------------------- 7. 圖檔
fig, axes = plt.subplots(1, 2, figsize=(15, 7))
for ax, metric_name in zip(axes, ["macro-F1", "ROC-AUC"]):
    imp = bootstrap_results[metric_name]
    mean_imp = imp.mean(axis=0)
    ci_lo = np.percentile(imp, 2.5, axis=0)
    ci_hi = np.percentile(imp, 97.5, axis=0)
    err_lo = mean_imp - ci_lo
    err_hi = ci_hi - mean_imp
    order = np.argsort(mean_imp)
    y_pos = np.arange(len(FEATURES))
    ax.barh(np.array(FEATURES)[order], mean_imp[order], color="#4c72b0",
            xerr=[err_lo[order], err_hi[order]], capsize=3)
    ax.axvline(0, color="gray", linestyle=":")
    ax.set_xlabel(f"Permutation importance (drop in {metric_name})")
    ax.set_title(f"Permutation Importance + 95% Bootstrap CI\n({metric_name})")
    ax.grid(alpha=0.3, axis="x")
plt.tight_layout()
plt.savefig(FIG / "perm_importance_bootstrap.png", dpi=150)
plt.close()

# 也輸出單獨的 macro-F1 圖（與既有風格一致）
fig, ax = plt.subplots(figsize=(9, 6))
imp = bootstrap_results["macro-F1"]
mean_imp = imp.mean(axis=0)
ci_lo = np.percentile(imp, 2.5, axis=0)
ci_hi = np.percentile(imp, 97.5, axis=0)
order = np.argsort(mean_imp)
ax.barh(np.array(FEATURES)[order], mean_imp[order], color="#4c72b0",
        xerr=[(mean_imp - ci_lo)[order], (ci_hi - mean_imp)[order]], capsize=3)
ax.axvline(0, color="gray", linestyle=":")
ax.set_xlabel("Permutation importance (drop in macro-F1)")
ax.set_title("Permutation Importance + 95% Bootstrap CI (macro-F1)")
for i, v in enumerate(mean_imp[order]):
    ax.text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=8)
ax.set_xlim(min(0, mean_imp.min() - 0.02), max(mean_imp.max() * 1.25, 0.05))
plt.tight_layout()
plt.savefig(FIG / "perm_importance_macrof1.png", dpi=150)
plt.close()

log("圖檔已輸出：")
for p in sorted(FIG.glob("perm_importance*.png")):
    log(f"  {p.relative_to(HERE)}")
log("")

log("=" * 74)
log("備註：Permutation importance 以「測試集」為評估資料，模型固定為 training data 訓練好的樹。")
log("      Bootstrap CI 用分層重抽樣（維持 1:4 類別比例）重複計算，取 2.5%/97.5% 百分位數。")
log("      信賴區間包含 0 的特徵，其重要性在統計上不顯著。")
log("=" * 74)

REPORT.write_text("\n".join(lines), encoding="utf-8")
print(f"\n摘要已寫入: {REPORT}")

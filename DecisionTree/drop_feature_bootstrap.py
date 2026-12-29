# -*- coding: utf-8 -*-
"""
Billboard 年終 Hot 100（2011-2020）熱門歌曲分類
Drop-Column（逐一拿掉特徵）+ Bootstrap CI —— 實驗三

做法：
  - 基準：前兩個實驗中 5-fold CV 熱門類 F1 最高的樹，也就是實驗二分段後的樹，使用全部 12 個特徵
  - 每次直接拿掉 1 個特徵，用剩下的 11 個特徵重新訓練一棵樹，
    比較熱門類 F1 比基準下降多少（正值 = 拿掉後變差，表示該特徵有幫助），
    並列出熱門類的 precision 與 recall
  - Bootstrap CI：對測試集做 (分層) bootstrap 重抽樣，重複計算下降量，
    取 2.5% / 97.5% 百分位數作為 95% 區間

模型：沿用 decision_tree_binned.py 的流程
  - 1000 筆，year+label 20 層分層 70/30 (seed=42)
  - 10 個連續特徵等頻分段，key 與 mode 維持原值
  - 5-fold CV 以熱門類 F1 選段數（3-10）與 max_depth（1-20）；拿掉特徵後沿用同一組設定，
    讓 13 棵樹之間只有「少了哪個特徵」不同
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import KBinsDiscretizer  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402
from sklearn.model_selection import (  # noqa: E402
    train_test_split,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.metrics import (  # noqa: E402
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent
DATA = HERE / "dataset" / "spotify_complete.csv"
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
REPORT = HERE / "results_drop_feature.txt"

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
NOT_CONTINUOUS = ["key", "mode"]  # 音高類別與大小調，不是連續數值，不分段

DEPTHS = range(1, 21)
BIN_COUNTS = range(3, 11)
N_BOOTSTRAP = 300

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
log("實驗三：逐一拿掉特徵 + Bootstrap CI（Billboard 2011-2020）")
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

# ---------------- 3. 5-fold CV 選段數與 max_depth（只用 training data，與實驗二相同）
def make_model(features, n_bins, depth):
    binning = ColumnTransformer(
        [("bin", KBinsDiscretizer(n_bins=n_bins, encode="ordinal", strategy="quantile",
                                  quantile_method="averaged_inverted_cdf"),
          [f for f in features if f not in NOT_CONTINUOUS])],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    return Pipeline([
        ("binning", binning),
        ("tree", DecisionTreeClassifier(max_depth=depth, random_state=SEED)),
    ])


# instrumentalness 有大量的 0，等頻切點會重複，KBinsDiscretizer 會自動合併並提出警告
warnings.filterwarnings("ignore", message="Bins whose width are too small")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
hit_f1 = make_scorer(f1_score, pos_label=1, zero_division=0)  # 熱門類 F1，沒有猜熱門時記為 0
cv_rows = [
    {"bins": k, "depth": d,
     "f1": cross_val_score(make_model(FEATURES, k, d), X_tr, y_tr, cv=cv, scoring=hit_f1).mean()}
    for k in BIN_COUNTS for d in DEPTHS
]
# 同分取段數較少、較淺的樹
best = max(cv_rows, key=lambda r: (round(r["f1"], 6), -r["bins"], -r["depth"]))
log(f"選定 {best['bins']} 段、max_depth = {best['depth']}（CV 熱門類 F1 = {best['f1']:.4f}）")
log("")


# --------------------------------- 4. 訓練基準樹，以及各拿掉 1 個特徵的 12 棵樹
def fit_and_predict(features):
    """用指定特徵重新分段並訓練，回傳模型與測試集的預測類別。"""
    m = make_model(features, best["bins"], best["depth"]).fit(X_tr[features], y_tr)
    return m, m.predict(X_te[features])


def hit_f1_score(y_true, pred):
    return f1_score(y_true, pred, pos_label=1, zero_division=0)


y_te_arr = y_te.to_numpy()
base_model, base_pred = fit_and_predict(FEATURES)
base_importance = dict(zip(base_model.named_steps["binning"].get_feature_names_out(),
                           base_model.named_steps["tree"].feature_importances_))
unused = [f for f in FEATURES if base_importance[f] == 0]
dropped = {f: fit_and_predict([c for c in FEATURES if c != f])[1] for f in FEATURES}

log("=" * 74)
log("A. 拿掉 1 個特徵後重新訓練，在測試集（300 筆）的表現")
log("=" * 74)
base_f1 = hit_f1_score(y_te_arr, base_pred)
drops = np.array([base_f1 - hit_f1_score(y_te_arr, dropped[f]) for f in FEATURES])


def hit_columns(pred):
    """熱門類的 precision、recall、抓到的熱門與誤報筆數。"""
    return (f"{precision_score(y_te_arr, pred, pos_label=1, zero_division=0):>11.4f}"
            f"{recall_score(y_te_arr, pred, pos_label=1, zero_division=0):>9.4f}"
            f"{int(((pred == 1) & (y_te_arr == 1)).sum()):>6}"
            f"{int(((pred == 1) & (y_te_arr == 0)).sum()):>6}")


log("precision、recall、F1 都是熱門類（label=1）的分數")
log(f"{'removed feature':<18}{'F1':>8}{'F1 drop':>10}{'precision':>11}{'recall':>9}"
    f"{'TP':>6}{'FP':>6}")
log(f"{'(none)':<18}{base_f1:>8.4f}{'-':>10}{hit_columns(base_pred)}")
for i in np.argsort(drops)[::-1]:
    log(f"{FEATURES[i]:<18}{base_f1 - drops[i]:>8.4f}{drops[i]:>+10.4f}{hit_columns(dropped[FEATURES[i]])}")
log("TP = 抓到的熱門筆數，FP = 誤報筆數")
log("")
log(f"基準樹沒有用到的特徵：{', '.join(unused) if unused else '無'}")
log("")

# ---------------------------------------------------------------- 5. Bootstrap CI
log("=" * 74)
log("B. Bootstrap 95%% 區間（n_bootstrap=%d，分層重抽樣）" % N_BOOTSTRAP)
log("=" * 74)

rng = np.random.default_rng(SEED)


def stratified_bootstrap_indices(y, rng):
    idx = []
    for c in np.unique(y):
        cls_idx = np.where(y == c)[0]
        idx.append(rng.choice(cls_idx, size=len(cls_idx), replace=True))
    return np.concatenate(idx)


bootstrap_drops = np.zeros((N_BOOTSTRAP, len(FEATURES)))
for b in range(N_BOOTSTRAP):
    idx = stratified_bootstrap_indices(y_te_arr, rng)
    yb = y_te_arr[idx]
    base = hit_f1_score(yb, base_pred[idx])
    for j, feat in enumerate(FEATURES):
        bootstrap_drops[b, j] = base - hit_f1_score(yb, dropped[feat][idx])

mean_drop = bootstrap_drops.mean(axis=0)
ci_lo, ci_hi = np.percentile(bootstrap_drops, [2.5, 97.5], axis=0)
log("\n--- 熱門類 F1 下降量 ---")
log(f"{'feature':<18}{'mean':>10}{'std':>10}{'CI2.5%':>10}{'CI97.5%':>11}  區間")
for i in np.argsort(mean_drop)[::-1]:
    note = "大於 0" if ci_lo[i] > 0 else ("小於 0" if ci_hi[i] < 0 else "包含 0")
    log(f"{FEATURES[i]:<18}{mean_drop[i]:>10.4f}{bootstrap_drops[:, i].std():>10.4f}"
        f"{ci_lo[i]:>10.4f}{ci_hi[i]:>11.4f}  {note}")
log("")

# ---------------------------------------------------------------- 6. 圖檔
order = np.argsort(mean_drop)
fig, ax = plt.subplots(figsize=(9, 6))
ax.barh(np.array(FEATURES)[order], mean_drop[order], color="#4c72b0",
        xerr=[(mean_drop - ci_lo)[order], (ci_hi - mean_drop)[order]], capsize=3)
ax.axvline(0, color="gray", linestyle=":")
ax.set_xlabel("Drop in hit F1 after removing the feature")
ax.set_title("Drop-column importance + 95% Bootstrap CI\n(hit F1)")
ax.grid(alpha=0.3, axis="x")
plt.tight_layout()
plt.savefig(FIG / "drop_feature_bootstrap.png", dpi=150)
plt.close()

log("圖檔已輸出：")
for p in sorted(FIG.glob("drop_feature*.png")):
    log(f"  {p.relative_to(HERE)}")
log("")

log("=" * 74)
log("備註：下降量 = 基準樹分數 - 拿掉該特徵後重新訓練的分數，正值表示拿掉後變差。")
log("      Bootstrap 只重抽測試集（維持 1:4 類別比例），13 棵樹保持固定。")
log("      區間包含 0 的特徵，現有資料不足以確認拿掉它會讓表現變差。")
log("=" * 74)

REPORT.write_text("\n".join(lines), encoding="utf-8")
print(f"\n摘要已寫入: {REPORT}")

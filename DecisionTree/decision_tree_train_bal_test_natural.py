# -*- coding: utf-8 -*-
"""
Billboard 年終 Hot 100（2011-2020）熱門歌曲分類
Decision Tree Classifier —— training 50/50、test 保持原始 1:4

設計：
  用下採樣平衡後的 training data 訓練一棵決策樹，再用 predict() 在維持原始
  1:4 比例的 test data 上評估。

切分邏輯：
  1. 1000 筆用 year + label（20 層）分層切成 train 500 / test 500
  2. 只在 train 這一側，每個 (year, label) 留 10 筆 -> 100 熱門 + 100 不熱門 = 200（50:50）
  3. test 維持 500 筆（熱門 100 / 不熱門 400，1:4），不做任何抽樣
  4. max_depth 只在 training data 內用 5-fold stratified CV 選（macro-F1）

輸出：
  results_train_bal_test_natural.txt
  figures/trainbal_*.png
"""

import sys
from pathlib import Path

import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text  # noqa: E402
from sklearn.model_selection import (  # noqa: E402
    train_test_split,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
)

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent
_DATA_CANDIDATES = [
    HERE/ "dataset" / "spotify_complete.csv"
]
DATA = next((p for p in _DATA_CANDIDATES if p.exists()), _DATA_CANDIDATES[0])
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
REPORT = HERE / "results_train_bal_test_natural.txt"

SEED = 42
YEARS = range(2011, 2021)
TOP_CUT = 20
PER_YEAR_PER_CLASS = 10
DEPTHS = list(range(1, 11))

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

lines = []


def log(msg=""):
    print(msg)
    lines.append(str(msg))


# ---------------------------------------------------------------- 1. 讀取資料
df = pd.read_csv(DATA, encoding="latin-1")
df = df[df["year"].isin(YEARS)].copy()
df["label"] = (df["rank"] <= TOP_CUT).astype(int)
df["strata"] = df["year"].astype(int).astype(str) + "_" + df["label"].astype(str)

log("=" * 74)
log("Decision Tree：training 50/50、test 保持原始 1:4（Billboard 2011-2020）")
log("=" * 74)
log(f"總筆數            : {len(df)}")
log(f"label=1（rank 1-20）  : {int((df['label'] == 1).sum())} 筆")
log(f"label=0（rank 21-100）: {int((df['label'] == 0).sum())} 筆")
log(f"使用特徵（{len(FEATURES)} 個）: {', '.join(FEATURES)}")
log("")

# ------------------------------------- 2. 先切 train 500 / test 500（維持 1:4）
train_full, test_full = train_test_split(
    df, test_size=0.5, random_state=SEED, stratify=df["strata"]
)

# ------------------------- 3. 只在 training data 上做 50:50（對 label=0 下採樣）
parts = []
for (year, label), grp in train_full.groupby(["year", "label"], sort=True):
    n = min(PER_YEAR_PER_CLASS, len(grp))
    if n < PER_YEAR_PER_CLASS:
        log(f"  [注意] {int(year)}_{label} 只有 {len(grp)} 筆，取 {n} 筆")
    parts.append(grp.sample(n=n, random_state=SEED))
train = pd.concat(parts).sort_index()

X_tr, y_tr = train[FEATURES], train["label"]
X_te, y_te = test_full[FEATURES], test_full["label"]

log("-" * 74)
log("資料切分")
log("-" * 74)
log(f"training data（已平衡）: {len(X_tr)} 筆（熱門 {int((y_tr == 1).sum())} / "
    f"不熱門 {int((y_tr == 0).sum())}）= 50:50")
log(f"test data（原始比例）  : {len(X_te)} 筆（熱門 {int((y_te == 1).sum())} / "
    f"不熱門 {int((y_te == 0).sum())}）= 1:{int((y_te == 0).sum() / (y_te == 1).sum())}")
log(f"  全部猜 0 的 accuracy 基準線: {1 - (y_te == 1).mean():.4f}")
log("")
log("平衡後 training data 分層檢查（year × label）：")
log(f"{'year_label':<14}{'筆數':>8}")
for name in sorted(train["strata"].unique()):
    log(f"{name:<14}{int((train['strata'] == name).sum()):>8}")
log("")

id_col = next((c for c in ("spotify_id", "id", "spotifyId", "spotifyID") if c in df.columns), None)
if id_col is not None:
    leak = len(set(train[id_col]) & set(test_full[id_col]))
    log(f"同一首歌跨 train/test 的 {id_col} 重複數：{leak} 組（既有腳本同樣情形，僅記錄）")
    log("")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def select_depth(X, y):
    """只用 training data 的 5-fold CV 選 max_depth（macro-F1，同分取較淺）。"""
    rows = []
    for d in DEPTHS:
        m = DecisionTreeClassifier(max_depth=d, random_state=SEED)
        acc = cross_val_score(m, X, y, cv=cv, scoring="accuracy").mean()
        f1m = cross_val_score(m, X, y, cv=cv, scoring="f1_macro").mean()
        m.fit(X, y)
        rows.append({"depth": d, "acc": acc, "f1": f1m,
                     "train_acc": accuracy_score(y, m.predict(X))})
    best = max(rows, key=lambda r: (round(r["f1"], 6), -r["depth"]))
    return best["depth"], rows


# ------------------------ 4. 主模型：balanced training data，選深度
log("-" * 74)
log("步驟 1：5-fold Stratified CV（balanced training data 200 筆內）選 max_depth")
log("-" * 74)
log(f"{'max_depth':>10}{'CV accuracy':>14}{'CV macro-F1':>15}{'train acc':>12}")
best_depth, cv_rows = select_depth(X_tr, y_tr)
for r in cv_rows:
    log(f"{r['depth']:>10}{r['acc']:>14.4f}{r['f1']:>15.4f}{r['train_acc']:>12.4f}")
best_row = next(r for r in cv_rows if r["depth"] == best_depth)
log("")
log(f"選定 max_depth = {best_depth}（CV macro-F1 = {best_row['f1']:.4f}，"
    f"CV accuracy = {best_row['acc']:.4f}）")
log("")

model = DecisionTreeClassifier(max_depth=best_depth, random_state=SEED).fit(X_tr, y_tr)


def evaluate(model, X, y):
    pred = model.predict(X)
    m = {
        "acc": accuracy_score(y, pred),
        "bacc": balanced_accuracy_score(y, pred),
        "prec": precision_score(y, pred, pos_label=1, zero_division=0),
        "rec": recall_score(y, pred, pos_label=1, zero_division=0),
        "f1": f1_score(y, pred, pos_label=1, zero_division=0),
        "f1m": f1_score(y, pred, average="macro", zero_division=0),
        "cm": confusion_matrix(y, pred),
    }
    log("-" * 74)
    log(f"test data（原始 1:4，n={len(y)}，熱門 {int((y == 1).sum())}）")
    log("-" * 74)
    log(f"accuracy          : {m['acc']:.4f}")
    log(f"  全部猜 0 的基準線: {1 - (y == 1).mean():.4f}")
    log(f"balanced accuracy : {m['bacc']:.4f}")
    log(f"熱門 (label=1) precision : {m['prec']:.4f}")
    log(f"熱門 (label=1) recall    : {m['rec']:.4f}")
    log(f"熱門 (label=1) F1-score  : {m['f1']:.4f}")
    log(f"macro F1          : {m['f1m']:.4f}")
    log("")
    log("classification_report：")
    log(classification_report(y, pred,
                              target_names=["不熱門 (rank 21-100)", "熱門 (rank 1-20)"],
                              digits=4, zero_division=0))
    cm = m["cm"]
    log("Confusion matrix（列=實際, 欄=預測）:")
    log(f"{'':>22}{'預測 0':>10}{'預測 1':>10}")
    log(f"{'實際 0 (不熱門)':<16}{cm[0, 0]:>10}{cm[0, 1]:>10}")
    log(f"{'實際 1 (熱門)':<18}{cm[1, 0]:>10}{cm[1, 1]:>10}")
    log("")
    return m


# ------------------------ 5. 評估：使用 predict() 產生分類
log("=" * 74)
log("步驟 2：以 predict() 評估平衡訓練模型")
log("=" * 74)
test_results = evaluate(model, X_te, y_te)
train_accuracy = accuracy_score(y_tr, model.predict(X_tr))
log(f"平衡訓練集 accuracy：{train_accuracy:.4f}")
log(f"訓練/測試 accuracy 差距：{train_accuracy - test_results['acc']:+.4f}")
log("")

log("Decision tree 規則（文字版，balanced training data）:")
log(export_text(model, feature_names=FEATURES, decimals=3))
log("")

fi = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False)
log("Feature importance（balanced 模型）：")
for name, val in fi.items():
    log(f"  {name:<18}{val:.4f}")
log("")
log(f"樹實際使用到的特徵（{len(fi[fi > 0])} 個）: {', '.join(fi[fi > 0].index)}")
log("")

# ---------------------------------------------------------------- 6. 圖檔
figure_names = []


def save_figure(filename, **kwargs):
    plt.savefig(FIG / filename, dpi=150, **kwargs)
    plt.close()
    figure_names.append(filename)


plt.figure(figsize=(30, 14))
plot_tree(model, feature_names=FEATURES,
          class_names=["Cold (21-100)", "Hit (1-20)"],
          filled=True, rounded=True, fontsize=8, proportion=False)
plt.title(f"Decision Tree (train 50/50, test 1:4, max_depth={best_depth})", fontsize=14)
plt.tight_layout()
save_figure("trainbal_decision_tree.png", bbox_inches="tight")

fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay(
    test_results["cm"], display_labels=["Cold (21-100)", "Hit (1-20)"],
).plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title(f"Balanced training / 1:4 test set (n={len(y_te)})")
plt.tight_layout()
save_figure("trainbal_confusion_matrix.png")

fig, ax = plt.subplots(figsize=(8, 6))
fi_plot = fi.sort_values()
ax.barh(fi_plot.index, fi_plot.values, color="#4c72b0")
ax.set_xlabel("Gini importance")
ax.set_title("Feature Importance (balanced training)")
for i, v in enumerate(fi_plot.values):
    if v > 0:
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=8)
ax.set_xlim(0, max(fi_plot.max() * 1.18, 0.05))
plt.tight_layout()
save_figure("trainbal_feature_importance.png")

fig, ax = plt.subplots(figsize=(8, 5))
d_ = [r["depth"] for r in cv_rows]
ax.errorbar(d_, [r["acc"] for r in cv_rows], marker="o", capsize=3, label="CV accuracy")
ax.errorbar(d_, [r["f1"] for r in cv_rows], marker="s", capsize=3, label="CV macro-F1")
ax.plot(d_, [r["train_acc"] for r in cv_rows], marker="^", linestyle="--",
        alpha=0.7, label="train accuracy")
ax.axvline(best_depth, color="red", linestyle=":", label=f"selected = {best_depth}")
ax.set_xlabel("max_depth")
ax.set_ylabel("score")
ax.set_title(f"Depth vs CV score (balanced train {len(y_tr)})")
ax.set_xticks(d_)
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
plt.tight_layout()
save_figure("trainbal_depth_vs_score.png")

log("圖檔已輸出：")
for filename in sorted(figure_names):
    log(f"  {(FIG / filename).relative_to(HERE)}")
log("")
REPORT.write_text("\n".join(lines), encoding="utf-8")
print(f"\n摘要已寫入: {REPORT}")

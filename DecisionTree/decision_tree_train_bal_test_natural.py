# -*- coding: utf-8 -*-
"""
Billboard 年終 Hot 100（2011-2020）熱門歌曲分類
Decision Tree Classifier —— 比較原比例訓練、類別加權及下採樣

設計：
  (A) 原比例訓練：使用全部 700 筆 training data，採用預設類別權重。
  (B) 類別加權：使用同一批 700 筆資料，設定 class_weight='balanced'。
  (C) 下採樣：使用下採樣後的 280 筆 training data，各類 140 筆。
  三組都用 predict() 在同一份維持原始 1:4 比例的 test data 上評估。

切分邏輯：
  1. 1000 筆用 year + label（20 層）分層切成 train 700 / test 300（與實驗一相同）
  2. C 組只在 train 這一側，每年保留 14 筆熱門、抽 14 筆不熱門（seed=42）
  3. test 維持 300 筆（熱門 60 / 不熱門 240，1:4），不做任何抽樣
  4. max_depth 只在 training data 內用 5-fold stratified CV 選（macro-F1）

輸出：
  results_train_bal_test_natural.txt
  每組各四張圖。A 組用 figures/trainbal_a_*.png，B 組用 figures/trainbal_b_*.png，
  C 組沿用 figures/trainbal_*.png 的既有檔名。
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
PER_YEAR_PER_CLASS = 14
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
log("Decision Tree 實驗二：原比例訓練、類別加權及下採樣（Billboard 2011-2020）")
log("=" * 74)
log(f"總筆數            : {len(df)}")
log(f"label=1（rank 1-20）  : {int((df['label'] == 1).sum())} 筆")
log(f"label=0（rank 21-100）: {int((df['label'] == 0).sum())} 筆")
log(f"使用特徵（{len(FEATURES)} 個）: {', '.join(FEATURES)}")
log("")

# ------------------------------------- 2. 先切 train 700 / test 300（維持 1:4）
train_full, test_full = train_test_split(
    df, test_size=0.3, random_state=SEED, stratify=df["strata"]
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
log(f"A、B 組 training data：{len(train_full)} 筆（熱門 {int((train_full['label'] == 1).sum())} / "
    f"不熱門 {int((train_full['label'] == 0).sum())}）")
log(f"C 組 training data（下採樣）: {len(X_tr)} 筆（熱門 {int((y_tr == 1).sum())} / "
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

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def select_depth(X, y, class_weight=None):
    """只用 training data 的 5-fold CV 選 max_depth（macro-F1，同分取較淺）。"""
    rows = []
    for d in DEPTHS:
        m = DecisionTreeClassifier(max_depth=d, random_state=SEED, class_weight=class_weight)
        acc = cross_val_score(m, X, y, cv=cv, scoring="accuracy").mean()
        f1m = cross_val_score(m, X, y, cv=cv, scoring="f1_macro").mean()
        m.fit(X, y)
        rows.append({"depth": d, "acc": acc, "f1": f1m,
                     "train_acc": accuracy_score(y, m.predict(X))})
    best = max(rows, key=lambda r: (round(r["f1"], 6), -r["depth"]))
    return best, rows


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


def save_figure(fig, prefix, name, **kwargs):
    path = FIG / f"{prefix}_{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150, **kwargs)
    plt.close(fig)
    log(f"  {path.relative_to(HERE)}")


def plot_results(prefix, title, model, fi, cv_rows, test_results):
    depth = model.get_depth()
    tree_width = max(30, min(75, model.get_n_leaves() * 1.2))
    fig, ax = plt.subplots(figsize=(tree_width, max(14, depth * 2)))
    plot_tree(model, feature_names=FEATURES,
              class_names=["Cold (21-100)", "Hit (1-20)"],
              filled=True, rounded=True, fontsize=8, proportion=False, ax=ax)
    ax.set_title(f"{title}: Decision tree (max_depth={model.max_depth})")
    save_figure(fig, prefix, "decision_tree", bbox_inches="tight")

    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(
        test_results["cm"], display_labels=["Cold (21-100)", "Hit (1-20)"],
    ).plot(ax=ax, cmap="Blues", values_format="d",
           im_kw={"vmin": 0, "vmax": y_te.value_counts().max()})
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"{title}\nConfusion matrix (test n={len(y_te)})")
    save_figure(fig, prefix, "confusion_matrix")

    fig, ax = plt.subplots(figsize=(8, 6))
    fi_plot = fi.sort_values()
    ax.barh(fi_plot.index, fi_plot.values, color="#4c72b0")
    ax.set_xlabel("Gini importance")
    ax.set_title(f"{title}: Feature importance")
    for i, v in enumerate(fi_plot.values):
        if v > 0:
            ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=8)
    ax.set_xlim(0, max(fi_plot.max() * 1.18, 0.05))
    save_figure(fig, prefix, "feature_importance")

    fig, ax = plt.subplots(figsize=(8, 5))
    depths = [r["depth"] for r in cv_rows]
    ax.plot(depths, [r["acc"] for r in cv_rows], marker="o", label="CV accuracy")
    ax.plot(depths, [r["f1"] for r in cv_rows], marker="s", label="CV macro-F1")
    ax.plot(depths, [r["train_acc"] for r in cv_rows], marker="^", linestyle="--",
            alpha=0.7, label="train accuracy")
    ax.axvline(model.max_depth, color="red", linestyle=":", label=f"selected = {model.max_depth}")
    ax.set_xlabel("max_depth")
    ax.set_ylabel("score")
    ax.set_title(f"{title}: Depth vs CV score")
    ax.set_xticks(depths)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    save_figure(fig, prefix, "depth_vs_score")


# ------------------------ 4. 各組以相同的選深度流程訓練，在同一份測試集評估
groups = (
    ("(A) 原比例訓練", "(A) Original training", "trainbal_a", train_full, None),
    ("(B) 類別加權", "(B) Class weighting", "trainbal_b", train_full, "balanced"),
    ("(C) 下採樣", "(C) Downsampling", "trainbal", train, None),
)
id_col = next((c for c in ("spotify_id", "id", "spotifyId", "spotifyID") if c in df.columns), None)
summary = []
for name, title, prefix, training_data, class_weight in groups:
    X_train, y_train = training_data[FEATURES], training_data["label"]
    log("=" * 74)
    log(f"{name}（訓練 {len(y_train)} 筆，class_weight={class_weight!r}）")
    log("=" * 74)
    if id_col is not None:
        repeated_songs = len(set(training_data[id_col]) & set(test_full[id_col]))
        log(f"同一首歌跨 train/test 的 {id_col} 重複數：{repeated_songs} 組")
    log("5-fold Stratified CV 選 max_depth")
    log(f"{'max_depth':>10}{'CV accuracy':>14}{'CV macro-F1':>15}{'train acc':>12}")
    best, cv_rows = select_depth(X_train, y_train, class_weight)
    for row in cv_rows:
        log(f"{row['depth']:>10}{row['acc']:>14.4f}{row['f1']:>15.4f}{row['train_acc']:>12.4f}")
    log(f"選定 max_depth = {best['depth']}（CV macro-F1 = {best['f1']:.4f}，"
        f"CV accuracy = {best['acc']:.4f}）")

    model = DecisionTreeClassifier(
        max_depth=best["depth"], random_state=SEED, class_weight=class_weight,
    ).fit(X_train, y_train)
    test_results = evaluate(model, X_te, y_te)
    summary.append((name, test_results))
    train_accuracy = accuracy_score(y_train, model.predict(X_train))
    log(f"訓練集 accuracy：{train_accuracy:.4f}")
    log(f"訓練/測試 accuracy 差距：{train_accuracy - test_results['acc']:+.4f}")
    log("")

    log("Decision tree 規則：")
    log(export_text(model, feature_names=FEATURES, decimals=3))
    fi = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False)
    log("Feature importance：")
    for feature, value in fi.items():
        log(f"  {feature:<18}{value:.4f}")
    log(f"樹實際使用到的特徵（{len(fi[fi > 0])} 個）：{', '.join(fi[fi > 0].index)}")
    log("")
    log("圖檔已輸出：")
    plot_results(prefix, title, model, fi, cv_rows, test_results)
    log("")

log("=" * 74)
log(f"測試結果總表（predict()，同一份 1:4 test data，n={len(y_te)}）")
log("=" * 74)
log(f"{'訓練方式':<18}{'Accuracy':>10}{'Hit recall':>12}{'Hit F1':>10}{'Macro-F1':>10}")
for name, scores in summary:
    log(f"{name:<18}{scores['acc']:>10.4f}{scores['rec']:>12.4f}"
        f"{scores['f1']:>10.4f}{scores['f1m']:>10.4f}")
log("")
REPORT.write_text("\n".join(lines), encoding="utf-8")
print(f"\n摘要已寫入: {REPORT}")

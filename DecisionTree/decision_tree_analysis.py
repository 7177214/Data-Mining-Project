# -*- coding: utf-8 -*-
"""
Billboard 年終 Hot 100（2011-2020）熱門歌曲分類
Decision Tree Classifier

設計：
  - 資料：spotify_complete.csv 中 year 2011-2020 共 1000 筆（每年 100 筆，rank 1-100）
  - 標籤：rank 1-20 -> 1（熱門）、rank 21-100 -> 0（不熱門）
  - 特徵：12 個 Spotify 音訊特徵（不含 rank / year / Popularity，避免資料洩漏）
  - 切分：與 DBSCAN 分析一致，以「year + label」共 20 層（每年 × 每類）分層隨機
    切 70/30，random_state=42
  - 模型選擇：在 training data 內做 5-fold stratified cross-validation，掃 max_depth 1-20，
    以熱門類（label=1）的 F1 選最佳深度（類別 1:4 不平衡，accuracy 會誤導）
  - 測試：test data 只在最後評估一次
"""

import sys
from pathlib import Path

import numpy as np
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
    confusion_matrix,
    ConfusionMatrixDisplay,
    make_scorer,
    precision_recall_fscore_support,
)

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent
DATA = HERE/ "dataset" / "spotify_complete.csv"
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
REPORT = HERE / "results_summary.txt"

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

lines = []


def log(msg=""):
    print(msg)
    lines.append(str(msg))


# ---------------------------------------------------------------- 1. 讀取資料
# 原始 CSV 不是 UTF-8，必須用 latin-1 讀取，否則會 UnicodeDecodeError
df = pd.read_csv(DATA, encoding="latin-1")
df = df[df["year"].isin(YEARS)].copy()

df["label"] = (df["rank"] <= TOP_CUT).astype(int)
df["stratum"] = np.where(df["rank"] <= TOP_CUT, "rank 1-20", "rank 21-100")

# 分層字串與 DBSCAN 分析一致：year + "_" + label，共 20 層
df["strata"] = df["year"].astype(int).astype(str) + "_" + df["label"].astype(str)

X = df[FEATURES]
y = df["label"]

log("=" * 68)
log("資料集：Billboard 年終 Hot 100，2011-2020")
log("=" * 68)
log(f"總筆數            : {len(df)}")
log(f"年份              : {df['year'].min()} - {df['year'].max()}（每年 {len(df) // 10} 筆）")
log(f"label=1（rank 1-20）  : {int((y == 1).sum())} 筆")
log(f"label=0（rank 21-100）: {int((y == 0).sum())} 筆")
log(f"使用特徵（{len(FEATURES)} 個）: {', '.join(FEATURES)}")
log(f"特徵缺失值總數    : {int(X.isna().sum().sum())}")
log("")

# ------------------------------------------- 2. 分層隨機切分 70/30 (seed=42)
X_tr, X_te, y_tr, y_te, s_tr, s_te, g_tr, g_te = train_test_split(
    X,
    y,
    df["stratum"],
    df["strata"],
    test_size=0.3,
    random_state=SEED,
    stratify=df["strata"],
)

log("-" * 68)
log("Stratified Random Split（year + label 共 20 層，每層各自 70:30，random_state=42）")
log("-" * 68)
log(f"training data : {len(X_tr)} 筆")
log(f"test data     : {len(X_te)} 筆")
log("")
log("分層檢查（rank 兩層）：")
log(f"{'層':<14}{'train':>8}{'test':>8}{'原始':>8}")
for name in ["rank 1-20", "rank 21-100"]:
    log(
        f"{name:<14}"
        f"{(s_tr == name).sum():>8}"
        f"{(s_te == name).sum():>8}"
        f"{(df['stratum'] == name).sum():>8}"
    )
log(f"{'合計':<12}{len(X_tr):>8}{len(X_te):>8}{len(df):>8}")
log("")
log("分層檢查（year × label 共 20 層）：")
log(f"{'year_label':<14}{'train':>8}{'test':>8}{'原始':>8}")
for name in sorted(df["strata"].unique()):
    log(
        f"{name:<14}"
        f"{(g_tr == name).sum():>8}"
        f"{(g_te == name).sum():>8}"
        f"{(df['strata'] == name).sum():>8}"
    )
log("")

# ------------------------- 3. 5-fold CV 選擇 max_depth（只用 training data）
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
hit_f1 = make_scorer(f1_score, pos_label=1, zero_division=0)  # 熱門類 F1，沒有猜熱門時記為 0
depths = range(1, 21)
cv_rows = []

log("-" * 68)
log("5-fold Stratified Cross-Validation（training data 內，選 max_depth）")
log("-" * 68)
log(f"{'max_depth':>10}{'CV accuracy':>14}{'CV hit F1':>15}{'train acc':>12}")
for d in depths:
    model = DecisionTreeClassifier(max_depth=d, random_state=SEED)
    acc = cross_val_score(model, X_tr, y_tr, cv=cv, scoring="accuracy")
    f1h = cross_val_score(model, X_tr, y_tr, cv=cv, scoring=hit_f1)
    model.fit(X_tr, y_tr)
    tr_acc = accuracy_score(y_tr, model.predict(X_tr))
    cv_rows.append({"depth": d, "acc": acc.mean(), "acc_std": acc.std(),
                    "f1": f1h.mean(), "f1_std": f1h.std(), "train_acc": tr_acc})
    log(f"{d:>10}{acc.mean():>14.4f}{f1h.mean():>15.4f}{tr_acc:>12.4f}")

# 以熱門類 F1 選最佳；同分取較淺（較簡單）的樹
best = max(cv_rows, key=lambda r: (round(r["f1"], 6), -r["depth"]))
best_depth = best["depth"]
log("")
log(f"選定 max_depth = {best_depth}（CV 熱門類 F1 = {best['f1']:.4f}，CV accuracy = {best['acc']:.4f}）")
log("")

# ------------------------------------------------- 4. 用最佳深度重訓並測試
model = DecisionTreeClassifier(max_depth=best_depth, random_state=SEED)
model.fit(X_tr, y_tr)

y_tr_pred = model.predict(X_tr)
y_te_pred = model.predict(X_te)

tr_acc = accuracy_score(y_tr, y_tr_pred)
te_acc = accuracy_score(y_te, y_te_pred)
prec = precision_score(y_te, y_te_pred, pos_label=1, zero_division=0)
rec = recall_score(y_te, y_te_pred, pos_label=1, zero_division=0)
f1 = f1_score(y_te, y_te_pred, pos_label=1, zero_division=0)

log("=" * 68)
log("最終模型（max_depth = %d）評估" % best_depth)
log("=" * 68)
log(f"training accuracy : {tr_acc:.4f}")
log(f"test accuracy     : {te_acc:.4f}   <- 全部猜 0 的基準線 = {1 - (y_te == 1).mean():.4f}")
log(f"熱門歌曲 (label=1) precision : {prec:.4f}")
log(f"熱門歌曲 (label=1) recall    : {rec:.4f}")
log(f"熱門歌曲 (label=1) F1-score  : {f1:.4f}")
log(f"訓練/測試準確率差距 : {tr_acc - te_acc:+.4f}")
log("")
log("各類別表現（test data）：")
log(f"{'類別':<20}{'precision':>10}{'recall':>10}{'F1':>10}{'筆數':>8}")
for name, *row in zip(["不熱門 (rank 21-100)", "熱門 (rank 1-20)"],
                      *precision_recall_fscore_support(y_te, y_te_pred, labels=[0, 1], zero_division=0)):
    log(f"{name:<20}{row[0]:>10.4f}{row[1]:>10.4f}{row[2]:>10.4f}{int(row[3]):>10}")
log("")
log("Confusion matrix（列=實際, 欄=預測）:")
cm = confusion_matrix(y_te, y_te_pred)
log(f"{'':>22}{'預測 0':>10}{'預測 1':>10}")
log(f"{'實際 0 (不熱門)':<16}{cm[0, 0]:>10}{cm[0, 1]:>10}")
log(f"{'實際 1 (熱門)':<18}{cm[1, 0]:>10}{cm[1, 1]:>10}")
log("")

log("Decision tree 規則（文字版）:")
log(export_text(model, feature_names=FEATURES, decimals=3))
log("")

fi = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False)
log("Feature importance：")
for name, val in fi.items():
    log(f"  {name:<18}{val:.4f}")
log("")
log(f"樹實際使用到的特徵（{len(fi[fi > 0])} 個）: {', '.join(fi[fi > 0].index)}")
log("")

# ---------------------------------------------------------------- 5. 輸出圖檔
# (a) 樹結構
plt.figure(figsize=(34, 16))
plot_tree(
    model,
    feature_names=FEATURES,
    class_names=["Cold (21-100)", "Hit (1-20)"],
    filled=True,
    rounded=True,
    fontsize=7,
    proportion=False,
)
plt.title(f"Decision Tree (max_depth={best_depth}) - Billboard 2011-2020", fontsize=14)
plt.tight_layout()
plt.savefig(FIG / "decision_tree.png", dpi=150, bbox_inches="tight")
plt.close()

# (b) confusion matrix
fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay(cm).plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
ax.set_xticklabels(["Pred 0 (21-100)", "Pred 1 (1-20)"])
ax.set_yticklabels(["Actual 0 (21-100)", "Actual 1 (1-20)"])
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title(f"Confusion Matrix (test n={len(y_te)})")
plt.tight_layout()
plt.savefig(FIG / "confusion_matrix.png", dpi=150)
plt.close()

# (c) feature importance
fig, ax = plt.subplots(figsize=(8, 6))
fi_plot = fi.sort_values()
ax.barh(fi_plot.index, fi_plot.values, color="#4c72b0")
ax.set_xlabel("Gini importance")
ax.set_title("Feature Importance (decision tree)")
for i, v in enumerate(fi_plot.values):
    if v > 0:
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=8)
ax.set_xlim(0, max(fi_plot.max() * 1.18, 0.05))
plt.tight_layout()
plt.savefig(FIG / "feature_importance.png", dpi=150)
plt.close()

# (d) max_depth 曲線
fig, ax = plt.subplots(figsize=(8, 5))
d_ = [r["depth"] for r in cv_rows]
ax.errorbar(d_, [r["acc"] for r in cv_rows], yerr=[r["acc_std"] for r in cv_rows],
            marker="o", capsize=3, label="5-fold CV accuracy")
ax.errorbar(d_, [r["f1"] for r in cv_rows], yerr=[r["f1_std"] for r in cv_rows],
            marker="s", capsize=3, label="5-fold CV hit F1")
ax.plot(d_, [r["train_acc"] for r in cv_rows], marker="^", linestyle="--",
        alpha=0.7, label="training accuracy (overfit check)")
ax.axvline(best_depth, color="red", linestyle=":", alpha=0.7,
           label=f"selected depth = {best_depth}")
ax.set_xlabel("max_depth")
ax.set_ylabel("score")
ax.set_title("Tree depth vs CV score (train 700 / 5 folds)")
ax.set_xticks(list(d_))
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(FIG / "depth_vs_score.png", dpi=150)
plt.close()

log("圖檔已輸出：")
for p in sorted(FIG.glob("*.png")):
    log(f"  {p.relative_to(HERE)}")
log("")
log("=" * 68)
log("備註：同一首歌可能連續兩年上榜（95 組 Spotify id 重複，特徵完全相同），")
log("其中 42 組跨越 rank 20 這條線，標籤相反，構成標籤雜訊，會限制模型可達的準確率。")
log("=" * 68)

REPORT.write_text("\n".join(lines), encoding="utf-8")
print(f"\n摘要已寫入: {REPORT}")

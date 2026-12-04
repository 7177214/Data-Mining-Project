# -*- coding: utf-8 -*-
"""
Billboard 年終 Hot 100（2011-2020）熱門歌曲分類
Decision Tree Classifier —— training 50/50、test 保持原始 1:4

動機：
  之前兩支腳本一個是「train/test 都 1:4」，一個是「train/test 都 50:50」。
  兩種都有缺點：
    - 都 1:4  ：accuracy 被多數類綁住（全部猜 0 就有 0.80），模型 0.77 很難解讀
    - 都 50:50：test 被人為改造成平衡，不代表真實世界的比例
  折衷的做法（也是教科書上的標準做法）：
    - 只在 training data 上做類別平衡（對 label=0 做下採樣）
    - test data 完全不動，維持真實的 1:4 → 評估結果可以直接對應到現實

注意：
  training data 被平衡成 50:50 之後，模型輸出的機率是「以 50:50 為前提」的，
  直接套 0.5 當門檻丟到 1:4 的 test 上會系統性高估「熱門」，
  所以本腳本另外用 training data 內的 out-of-fold 機率挑一個合適的門檻。

切分邏輯：
  1. 1000 筆用 year + label（20 層）分層切成 train 500 / test 500
  2. 只在 train 這一側，每個 (year, label) 留 10 筆 -> 100 熱門 + 100 不熱門 = 200（50:50）
  3. test 維持 500 筆（熱門 100 / 不熱門 400，1:4），不做任何抽樣
  4. max_depth 只在 training data 內用 5-fold stratified CV 選（macro-F1）

輸出（不覆蓋既有檔案）：
  results_train_bal_test_natural.txt
  figures/trainbal_*.png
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
    cross_val_predict,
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
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
)

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent
_DATA_CANDIDATES = [
    HERE.parent / "Billboard-Year-End-Top-Songs" / "spotify_complete.csv",
    HERE.parents[2] / "Billboard-Year-End-Top-Songs" / "spotify_complete.csv",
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


def evaluate(name, model, X, y, thr=0.5, note=""):
    proba = model.predict_proba(X)[:, 1]
    # 用 > 而不是 >=：樹的葉節點可能剛好 50/50（proba=0.5），
    # sklearn 的 predict() 對這種平手會判成 class 0，這裡保持一致
    pred = (proba > thr).astype(int)
    m = {
        "name": name,
        "n": len(y),
        "thr": thr,
        "acc": accuracy_score(y, pred),
        "bacc": balanced_accuracy_score(y, pred),
        "prec": precision_score(y, pred, pos_label=1, zero_division=0),
        "rec": recall_score(y, pred, pos_label=1, zero_division=0),
        "f1": f1_score(y, pred, pos_label=1, zero_division=0),
        "f1m": f1_score(y, pred, average="macro", zero_division=0),
        "auc": roc_auc_score(y, proba),
        "ap": average_precision_score(y, proba),
        "cm": confusion_matrix(y, pred),
        "pred": pred,
        "proba": proba,
    }
    log("-" * 74)
    log(f"{name}（n={len(y)}，熱門 {int((y == 1).sum())}）{note}")
    log("-" * 74)
    log(f"accuracy          : {m['acc']:.4f}")
    log(f"  全部猜 0 的基準線: {1 - (y == 1).mean():.4f}")
    log(f"balanced accuracy : {m['bacc']:.4f}")
    log(f"熱門 (label=1) precision : {m['prec']:.4f}")
    log(f"熱門 (label=1) recall    : {m['rec']:.4f}")
    log(f"熱門 (label=1) F1-score  : {m['f1']:.4f}")
    log(f"macro F1          : {m['f1m']:.4f}")
    log(f"ROC-AUC           : {m['auc']:.4f}   （0.5 = 亂猜，不受類別比例影響）")
    log(f"PR-AUC (average precision) : {m['ap']:.4f}   "
        f"（亂猜的水準 = 熱門比例 {float((y == 1).mean()):.4f}）")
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


# ------------------------ 5. 評估：先看「直接套 0.5 門檻」會發生什麼
log("=" * 74)
log("步驟 2：balanced training data 的模型，直接套 predict()（門檻 0.5）丟到 1:4 test")
log("=" * 74)
tr_m = evaluate("training data（50:50）", model, X_tr, y_tr, note="  <- 只用來看是否過擬合")
te_05 = evaluate("test data（原始 1:4）—— 門檻 0.5", model, X_te, y_te, thr=0.5)

# ------------------------ 6. 門檻校正：用 training data 的 out-of-fold 機率挑門檻
log("=" * 74)
log("步驟 3：門檻校正（只用 training data 的 out-of-fold 機率，不碰 test）")
log("=" * 74)
oof = cross_val_predict(
    DecisionTreeClassifier(max_depth=best_depth, random_state=SEED),
    X_tr, y_tr, cv=cv, method="predict_proba",
)[:, 1]

grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
grid_rows = []
for t in grid:
    p = (oof > t).astype(int)
    grid_rows.append({
        "thr": t,
        "f1": f1_score(y_tr, p, pos_label=1, zero_division=0),
        "f1m": f1_score(y_tr, p, average="macro", zero_division=0),
        "rec": recall_score(y_tr, p, pos_label=1, zero_division=0),
        "prec": precision_score(y_tr, p, pos_label=1, zero_division=0),
    })
best_thr_row = max(grid_rows, key=lambda r: (round(r["f1"], 6), -r["thr"]))
best_thr = float(best_thr_row["thr"])
log(f"OOF 機率上，讓熱門類 F1 最大的門檻 = {best_thr:.2f}"
    f"（OOF F1 = {best_thr_row['f1']:.4f}，recall = {best_thr_row['rec']:.4f}，"
    f"precision = {best_thr_row['prec']:.4f}）")
log(f"對照：門檻 0.50 時的 OOF F1 = "
    f"{next(r['f1'] for r in grid_rows if abs(r['thr'] - 0.5) < 1e-9):.4f}")
log("")
te_cal = evaluate(f"test data（原始 1:4）—— 校正後門檻 {best_thr:.2f}",
                  model, X_te, y_te, thr=best_thr,
                  note="  <- 同一個模型，只換決策門檻")

log(f"訓練/測試 accuracy 差距（門檻 0.5）：{tr_m['acc'] - te_05['acc']:+.4f}")
log(f"訓練/測試 accuracy 差距（校正門檻）：{tr_m['acc'] - te_cal['acc']:+.4f}")
log("")

# ------------------------ 7. 對照組：同樣的 1:4 test，不同訓練策略
log("=" * 74)
log("步驟 4：對照組（全部用同一個 1:4 test 評估，test 完全沒被動過）")
log("=" * 74)

# A. 不平衡訓練：train 500（1:4），不做任何處理
depth_a, _ = select_depth(train_full[FEATURES], train_full["label"])
model_a = DecisionTreeClassifier(max_depth=depth_a, random_state=SEED).fit(
    train_full[FEATURES], train_full["label"]
)
res_a = evaluate(f"(A) 不平衡訓練 500 筆（1:4, depth={depth_a}）",
                 model_a, X_te, y_te, thr=0.5)

# B. class_weight='balanced'：不丟資料
depth_b, _ = select_depth(train_full[FEATURES], train_full["label"], class_weight="balanced")
model_b = DecisionTreeClassifier(max_depth=depth_b, random_state=SEED,
                                 class_weight="balanced").fit(
    train_full[FEATURES], train_full["label"]
)
res_b = evaluate(f"(B) class_weight='balanced' 500 筆（1:4, depth={depth_b}）",
                 model_b, X_te, y_te, thr=0.5)

log("=" * 74)
log("總表：同一個 1:4 test（n=500，熱門 100），全部猜 0 的 accuracy = 0.8000")
log("=" * 74)
log(f"{'訓練方式':<44}{'門檻':>7}{'acc':>9}{'F1(hit)':>10}{'macroF1':>10}{'AUC':>9}{'PR-AUC':>9}")
table_rows = [
    ("(A) 不平衡訓練 500（1:4）", res_a),
    ("(B) class_weight 500（1:4）", res_b),
    ("(C) 平衡訓練 200（50:50）", te_05),
    (f"(D) 平衡訓練 200（50:50, 校正門檻）", te_cal),
]
for label, m in table_rows:
    log(f"{label:<44}{m['thr']:>7.2f}{m['acc']:>9.4f}{m['f1']:>10.4f}"
        f"{m['f1m']:>10.4f}{m['auc']:>9.4f}{m['ap']:>9.4f}")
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

# ---------------------------------------------------------------- 8. 圖檔
plt.figure(figsize=(30, 14))
plot_tree(model, feature_names=FEATURES,
          class_names=["Cold (21-100)", "Hit (1-20)"],
          filled=True, rounded=True, fontsize=8, proportion=False)
plt.title(f"Decision Tree (train 50/50, test 1:4, max_depth={best_depth})", fontsize=14)
plt.tight_layout()
plt.savefig(FIG / "trainbal_decision_tree.png", dpi=150, bbox_inches="tight")
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, m, title in (
    (axes[0], te_05, f"Threshold 0.50 (acc={te_05['acc']:.2f})"),
    (axes[1], te_cal, f"Threshold {best_thr:.2f} (acc={te_cal['acc']:.2f})"),
):
    ConfusionMatrixDisplay(m["cm"]).plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_xticklabels(["Pred 0 (21-100)", "Pred 1 (1-20)"])
    ax.set_yticklabels(["Actual 0 (21-100)", "Actual 1 (1-20)"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title, fontsize=10)
fig.suptitle("Balanced training / 1:4 test (n=500)", fontsize=12)
plt.tight_layout()
plt.savefig(FIG / "trainbal_confusion_matrix.png", dpi=150)
plt.close()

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
plt.savefig(FIG / "trainbal_feature_importance.png", dpi=150)
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
d_ = [r["depth"] for r in cv_rows]
axes[0].errorbar(d_, [r["acc"] for r in cv_rows], marker="o", capsize=3, label="CV accuracy")
axes[0].errorbar(d_, [r["f1"] for r in cv_rows], marker="s", capsize=3, label="CV macro-F1")
axes[0].plot(d_, [r["train_acc"] for r in cv_rows], marker="^", linestyle="--",
             alpha=0.7, label="train accuracy")
axes[0].axvline(best_depth, color="red", linestyle=":", label=f"selected = {best_depth}")
axes[0].set_xlabel("max_depth")
axes[0].set_ylabel("score")
axes[0].set_title("Depth vs CV score (balanced train 200)")
axes[0].set_xticks(d_)
axes[0].grid(alpha=0.3)
axes[0].legend(fontsize=8)

axes[1].plot([r["thr"] for r in grid_rows], [r["f1"] for r in grid_rows],
             label="OOF F1 (hit)", color="#c44e52")
axes[1].plot([r["thr"] for r in grid_rows], [r["f1m"] for r in grid_rows],
             label="OOF macro-F1", color="#4c72b0")
axes[1].axvline(0.5, color="gray", linestyle=":", label="default 0.50")
axes[1].axvline(best_thr, color="red", linestyle="--", label=f"selected {best_thr:.2f}")
axes[1].set_xlabel("decision threshold")
axes[1].set_ylabel("score")
axes[1].set_title("Threshold tuning (out-of-fold, training only)")
axes[1].grid(alpha=0.3)
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.savefig(FIG / "trainbal_depth_and_threshold.png", dpi=150)
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fpr, tpr, _ = roc_curve(y_te, te_05["proba"])
axes[0].plot(fpr, tpr, label=f"balanced model (AUC={te_05['auc']:.3f})", color="#c44e52")
axes[0].plot([0, 1], [0, 1], linestyle=":", color="gray", label="random (0.500)")
axes[0].set_xlabel("False positive rate")
axes[0].set_ylabel("True positive rate")
axes[0].set_title("ROC curve on 1:4 test")
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.3)

pr, rc, _ = precision_recall_curve(y_te, te_05["proba"])
axes[1].plot(rc, pr, label=f"balanced model (AP={te_05['ap']:.3f})", color="#4c72b0")
axes[1].axhline(float((y_te == 1).mean()), linestyle=":", color="gray",
                label=f"random ({float((y_te == 1).mean()):.2f})")
axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].set_title("Precision-Recall curve on 1:4 test")
axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig(FIG / "trainbal_roc_pr.png", dpi=150)
plt.close()

log("圖檔已輸出：")
for p in sorted(FIG.glob("trainbal_*.png")):
    log(f"  {p.relative_to(HERE)}")
log("")
log("=" * 74)
log("備註 1：test 完全沒被抽樣或改造，維持真實 1:4，所以 accuracy 的基準線仍是 0.8000。")
log("備註 2：training 被平衡成 50:50 後，模型機率以 50:50 為前提，直接套 0.5 門檻")
log("        會在 1:4 的 test 上高估「熱門」，這也是 accuracy 掉到基準線以下的主因；")
log("        因此另外用 training data 的 out-of-fold 機率挑門檻（步驟 3）。")
log("備註 3：AUC / PR-AUC 不受門檻與類別比例影響，是最能公平比較各訓練方式的指標。")
log("=" * 74)

REPORT.write_text("\n".join(lines), encoding="utf-8")
print(f"\n摘要已寫入: {REPORT}")

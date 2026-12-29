# -*- coding: utf-8 -*-
"""
Billboard 年終 Hot 100（2011-2020）熱門歌曲分類
Decision Tree Classifier —— 實驗二：連續特徵先分段，再訓練決策樹

設計：
  1. 用與實驗一相同的切分（year + label 共 20 層，70/30，seed=42）
  2. 先分析實驗一的樹與訓練集，決定怎麼切分
       - 實驗一的切點切得很細，常只為了分出幾首歌 -> 先分段，讓樹只能在段與段之間切
       - 多數特徵分布偏斜，等寬分段會讓大部分歌曲擠在同一段 -> 採用等頻分段
  3. 10 個連續特徵做等頻分段；key（音高類別）與 mode（0/1）不是連續數值，維持原值
  4. 段數（3-10）與 max_depth（1-20）一起用 training data 內的 5-fold CV 選（熱門類 F1）
     分段的邊界只用每一折的訓練部分計算，驗證資料與測試資料都不參與
  5. test data 只在最後評估一次，並與實驗一（未分段）比較
  6. 另外比較限制葉節點最少筆數（1、5、10、20 筆）的效果：使用未分段的原始特徵，
     每種筆數各自用同樣的 5-fold CV 選 max_depth；1 筆等於不限制，也就是實驗一

輸出：
  results_binned.txt
  figures/binned_*.png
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
DATA = HERE / "dataset" / "spotify_complete.csv"
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
REPORT = HERE / "results_binned.txt"

SEED = 42
YEARS = range(2011, 2021)
TOP_CUT = 20
DEPTHS = list(range(1, 21))
BIN_COUNTS = list(range(3, 11))
LEAF_SIZES = [1, 5, 10, 20]  # 每個葉節點至少要有幾筆訓練紀錄
SMALL = 5  # 「只有幾首歌」的定義：5 筆以下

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
NOT_CONTINUOUS = ["key", "mode"]
CONTINUOUS = [f for f in FEATURES if f not in NOT_CONTINUOUS]

lines = []


def log(msg=""):
    print(msg)
    lines.append(str(msg))


# ---------------------------------------------------------------- 1. 讀取資料
df = pd.read_csv(DATA, encoding="latin-1")
df = df[df["year"].isin(YEARS)].copy()
df["label"] = (df["rank"] <= TOP_CUT).astype(int)
df["strata"] = df["year"].astype(int).astype(str) + "_" + df["label"].astype(str)

train, test = train_test_split(
    df, test_size=0.3, random_state=SEED, stratify=df["strata"]
)
X_tr, y_tr = train[FEATURES], train["label"]
X_te, y_te = test[FEATURES], test["label"]

log("=" * 74)
log("Decision Tree 實驗二：連續特徵先分段，再訓練決策樹（Billboard 2011-2020）")
log("=" * 74)
log(f"總筆數        : {len(df)}")
log(f"training data : {len(train)} 筆（熱門 {int((y_tr == 1).sum())} / 不熱門 {int((y_tr == 0).sum())}）")
log(f"test data     : {len(test)} 筆（熱門 {int((y_te == 1).sum())} / 不熱門 {int((y_te == 0).sum())}）")
log(f"連續特徵（{len(CONTINUOUS)} 個，要分段）  : {', '.join(CONTINUOUS)}")
log(f"非連續特徵（{len(NOT_CONTINUOUS)} 個，維持原值）: {', '.join(NOT_CONTINUOUS)}")
log("")
log("重複曲目檢查：")
log(f"  不同的 Spotify id                   : {df['Spotify id'].nunique()} 個")
log(f"  同時出現在 train 與 test 的 Spotify id : "
    f"{len(set(train['Spotify id']) & set(test['Spotify id']))} 個")
same_year = df[df.duplicated(["year", "Spotify id"], keep=False)]
for _, r in same_year.iterrows():
    log(f"  同一年共用同一個 Spotify id          : {int(r['year'])} 年第 {int(r['rank'])} 名 {r['title']}")
log("")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


hit_f1 = make_scorer(f1_score, pos_label=1, zero_division=0)  # 熱門類 F1，沒有猜熱門時記為 0


def cv_hit_f1(model):
    return cross_val_score(model, X_tr, y_tr, cv=cv, scoring=hit_f1).mean()


# ------------------------------------ 2. 分析實驗一，決定怎麼切分（只看 training data）
base_rows = [
    {"depth": d, "f1": cv_hit_f1(DecisionTreeClassifier(max_depth=d, random_state=SEED))}
    for d in DEPTHS
]
base_best = max(base_rows, key=lambda r: (round(r["f1"], 6), -r["depth"]))
base_model = DecisionTreeClassifier(max_depth=base_best["depth"], random_state=SEED)
base_model.fit(X_tr, y_tr)


def tree_shape(tree_model):
    """回傳葉節點數、5 筆以下的葉節點數、分裂次數、其中一側在 5 筆以下的分裂次數。"""
    t = tree_model.tree_
    n = t.n_node_samples
    leaf = t.children_left == -1
    split = np.where(~leaf)[0]
    smaller = np.minimum(n[t.children_left[split]], n[t.children_right[split]])
    return int(leaf.sum()), int((n[leaf] <= SMALL).sum()), len(split), int((smaller <= SMALL).sum())


log("=" * 74)
log("A. 分析實驗一的樹（max_depth = %d，training data）" % base_best["depth"])
log("=" * 74)
n_leaf, n_small_leaf, n_split, n_small_split = tree_shape(base_model)
log(f"葉節點：{n_leaf} 個，其中 {n_small_leaf} 個只有 {SMALL} 筆以下")
log(f"分裂  ：{n_split} 次，其中 {n_small_split} 次只為了分出 {SMALL} 筆以下的歌")
log("")
log("各連續特徵的切點，以及切點之間的訓練筆數：")
t = base_model.tree_
for f in CONTINUOUS:
    th = np.sort(t.threshold[t.feature == FEATURES.index(f)])
    if len(th) == 0:
        log(f"  {f:<18}（沒有用到）")
        continue
    pos = np.searchsorted(np.sort(X_tr[f].to_numpy()), th, side="right")
    counts = np.diff(np.concatenate([[0], pos, [len(X_tr)]]))
    log(f"  {f:<18}切點 {', '.join(f'{v:.3f}' for v in th)}")
    log(f"  {'':<18}筆數 {', '.join(str(c) for c in counts)}")
log("")

log("各連續特徵的偏態，以及切成 5 段時筆數最多的一段占訓練集的比例：")
log(f"  {'feature':<18}{'偏態':>8}{'等寬':>10}{'等頻':>10}")
for f in CONTINUOUS:
    v = X_tr[f]
    width = pd.cut(v, 5).value_counts().max() / len(v)
    freq = pd.qcut(v, 5, duplicates="drop").value_counts().max() / len(v)
    log(f"  {f:<18}{v.skew():>8.2f}{width:>10.1%}{freq:>10.1%}")
log("")
log("決定：採等頻分段，讓單一特徵的每一段都有足夠的歌，切點不會只隔開幾首歌。")
log("      段數不直接指定，下一步用 training data 的 5-fold CV 選。")
log("")


# ---------------------------- 3. 5-fold CV 選段數與 max_depth（只用 training data）
def make_model(n_bins, depth):
    binning = ColumnTransformer(
        [("bin", KBinsDiscretizer(n_bins=n_bins, encode="ordinal", strategy="quantile",
                                  quantile_method="averaged_inverted_cdf"), CONTINUOUS)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    return Pipeline([
        ("binning", binning),
        ("tree", DecisionTreeClassifier(max_depth=depth, random_state=SEED)),
    ])


# instrumentalness 有大量的 0，等頻切點會重複，KBinsDiscretizer 會自動合併並提出警告
warnings.filterwarnings("ignore", message="Bins whose width are too small")

cv_rows = [
    {"bins": k, "depth": d, "f1": cv_hit_f1(make_model(k, d))}
    for k in BIN_COUNTS for d in DEPTHS
]
# 以熱門類 F1 選最佳；同分取段數較少、較淺的樹
best = max(cv_rows, key=lambda r: (round(r["f1"], 6), -r["bins"], -r["depth"]))

log("=" * 74)
log("B. 5-fold Stratified CV 熱門類 F1（training data 內，列=max_depth，欄=段數）")
log("=" * 74)
cv_table = pd.DataFrame(cv_rows).pivot(index="depth", columns="bins", values="f1")
log(f"{'max_depth':>10}" + "".join(f"{str(k) + ' 段':>9}" for k in BIN_COUNTS) + f"{'未分段':>9}")
for d in DEPTHS:
    log(f"{d:>10}" + "".join(f"{cv_table.loc[d, k]:>10.4f}" for k in BIN_COUNTS)
        + f"{base_rows[d - 1]['f1']:>12.4f}")
log("")
log(f"選定 {best['bins']} 段、max_depth = {best['depth']}（CV 熱門類 F1 = {best['f1']:.4f}；"
    f"未分段最佳為 {base_best['f1']:.4f}）")
log("")

# -------------------------------------------- 4. 用選定的設定重訓，列出分段邊界
model = make_model(best["bins"], best["depth"]).fit(X_tr, y_tr)
binning, tree = model.named_steps["binning"], model.named_steps["tree"]
names = list(binning.get_feature_names_out())
edges = dict(zip(CONTINUOUS, binning.named_transformers_["bin"].bin_edges_))
binned_tr = pd.DataFrame(np.asarray(binning.transform(X_tr)), columns=names)

log("=" * 74)
log(f"C. 分段邊界（{best['bins']} 段等頻，由 700 筆 training data 計算；重複的切點已合併）")
log("=" * 74)
for f in CONTINUOUS:
    counts = binned_tr[f].value_counts().sort_index().astype(int)
    inner = edges[f][1:-1]
    log(f"  {f:<18}{len(counts)} 段  切點 {', '.join(f'{v:.4g}' for v in inner)}")
    log(f"  {'':<18}      筆數 {', '.join(str(c) for c in counts)}")
log("")

# ---------------------------------------------------------------- 5. 測試
def evaluate(m):
    pred = m.predict(X_te)
    return {
        "train_acc": accuracy_score(y_tr, m.predict(X_tr)),
        "acc": accuracy_score(y_te, pred),
        "prec": precision_score(y_te, pred, pos_label=1, zero_division=0),
        "rec": recall_score(y_te, pred, pos_label=1, zero_division=0),
        "f1": f1_score(y_te, pred, pos_label=1, zero_division=0),
        "cm": confusion_matrix(y_te, pred),
        "pred": pred,
    }


res_base, res = evaluate(base_model), evaluate(model)

log("=" * 74)
log(f"D. 測試結果（同一份 test data，n={len(y_te)}，熱門 {int((y_te == 1).sum())}）")
log("=" * 74)
rows = [
    ("max_depth", base_best["depth"], best["depth"], "d"),
    ("training accuracy", res_base["train_acc"], res["train_acc"], ".4f"),
    ("test accuracy", res_base["acc"], res["acc"], ".4f"),
    ("訓練/測試差距", res_base["train_acc"] - res_base["acc"], res["train_acc"] - res["acc"], "+.4f"),
    ("熱門 precision", res_base["prec"], res["prec"], ".4f"),
    ("熱門 recall", res_base["rec"], res["rec"], ".4f"),
    ("熱門 F1", res_base["f1"], res["f1"], ".4f"),
    ("抓到的熱門", int(res_base["cm"][1, 1]), int(res["cm"][1, 1]), "d"),
    ("誤報", int(res_base["cm"][0, 1]), int(res["cm"][0, 1]), "d"),
]
shape_base, shape = tree_shape(base_model), tree_shape(tree)
rows += [
    ("葉節點", shape_base[0], shape[0], "d"),
    (f"{SMALL} 筆以下的葉節點", shape_base[1], shape[1], "d"),
    ("分裂次數", shape_base[2], shape[2], "d"),
    (f"只分出 {SMALL} 筆以下的分裂", shape_base[3], shape[3], "d"),
]
log(f"{'指標':<24}{'實驗一 未分段':>12}{'實驗二 分段':>12}")
for name, a, b, fmt in rows:
    log(f"{name:<24}{format(a, fmt):>14}{format(b, fmt):>14}")
all_zero = np.zeros(len(y_te), dtype=int)
log(f"全部猜 0 的基準線：accuracy {accuracy_score(y_te, all_zero):.4f}、"
    f"熱門 F1 {f1_score(y_te, all_zero, pos_label=1, zero_division=0):.4f}")
log("")
log("各類別表現（實驗二，test data）：")
log(f"{'類別':<20}{'precision':>10}{'recall':>10}{'F1':>10}{'筆數':>8}")
for name, *row in zip(["不熱門 (rank 21-100)", "熱門 (rank 1-20)"],
                      *precision_recall_fscore_support(y_te, res["pred"], labels=[0, 1], zero_division=0)):
    log(f"{name:<20}{row[0]:>10.4f}{row[1]:>10.4f}{row[2]:>10.4f}{int(row[3]):>10}")
log("")
cm = res["cm"]
log("Confusion matrix（實驗二，列=實際, 欄=預測）:")
log(f"{'':>22}{'預測 0':>10}{'預測 1':>10}")
log(f"{'實際 0 (不熱門)':<16}{cm[0, 0]:>10}{cm[0, 1]:>10}")
log(f"{'實際 1 (熱門)':<18}{cm[1, 0]:>10}{cm[1, 1]:>10}")
log("")

log("Decision tree 規則（連續特徵的數值是段的編號，由 0 開始）：")
log(export_text(tree, feature_names=names, decimals=1))
fi = pd.Series(tree.feature_importances_, index=names).sort_values(ascending=False)
log("Feature importance：")
for name, val in fi.items():
    log(f"  {name:<18}{val:.4f}")
log("")

# ------------------------- 6. 比較：限制葉節點最少筆數（未分段的原始特徵）
def leaf_tree(depth, leaf_size):
    return DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf_size, random_state=SEED)


leaf_cv = pd.DataFrame(
    {k: [cv_hit_f1(leaf_tree(d, k)) for d in DEPTHS] for k in LEAF_SIZES}, index=DEPTHS
)
leaf_rows = []
for k in LEAF_SIZES:
    d = max(DEPTHS, key=lambda d: (round(leaf_cv.loc[d, k], 6), -d))  # 同分取較淺的樹
    m = leaf_tree(d, k).fit(X_tr, y_tr)
    leaf_rows.append({"size": k, "depth": d, "cv": leaf_cv.loc[d, k], "leaves": m.get_n_leaves(), **evaluate(m)})
# 以 CV 熱門類 F1 選最佳；同分取限制較嚴的設定
leaf_best = max(leaf_rows, key=lambda r: (round(r["cv"], 6), r["size"]))

log("=" * 74)
log("E. 比較：限制葉節點最少筆數（未分段的原始特徵；1 筆 = 不限制 = 實驗一）")
log("=" * 74)
log("5-fold CV 熱門類 F1（training data 內，列=max_depth，欄=葉節點最少筆數）")
log(f"{'max_depth':>10}" + "".join(f"{str(k) + ' 筆':>9}" for k in LEAF_SIZES))
for d in DEPTHS:
    log(f"{d:>10}" + "".join(f"{leaf_cv.loc[d, k]:>10.4f}" for k in LEAF_SIZES))
log("")
log(f"CV 選定：每個葉節點至少 {leaf_best['size']} 筆、max_depth = {leaf_best['depth']}"
    f"（CV 熱門類 F1 = {leaf_best['cv']:.4f}）")
log("")
log("各筆數以 CV 選出的 max_depth 重訓後的結果（test data 只作觀察，不用來選設定）：")
log(f"{'指標':<24}" + "".join(f"{str(k) + ' 筆':>11}" for k in LEAF_SIZES))
for name, value, fmt in [
    ("max_depth", lambda r: r["depth"], "d"),
    ("CV 熱門 F1", lambda r: r["cv"], ".4f"),
    ("葉節點", lambda r: r["leaves"], "d"),
    ("training accuracy", lambda r: r["train_acc"], ".4f"),
    ("test accuracy", lambda r: r["acc"], ".4f"),
    ("訓練/測試差距", lambda r: r["train_acc"] - r["acc"], "+.4f"),
    ("熱門 precision", lambda r: r["prec"], ".4f"),
    ("熱門 recall", lambda r: r["rec"], ".4f"),
    ("熱門 F1", lambda r: r["f1"], ".4f"),
    ("抓到的熱門", lambda r: int(r["cm"][1, 1]), "d"),
    ("誤報", lambda r: int(r["cm"][0, 1]), "d"),
]:
    log(f"{name:<24}" + "".join(f"{format(value(r), fmt):>12}" for r in leaf_rows))
log("")

# ---------------------------------------------------------------- 7. 輸出圖檔
title = f"Binned features ({best['bins']} equal-frequency bins)"

fig, ax = plt.subplots(figsize=(max(30, min(75, tree.get_n_leaves() * 1.2)), max(14, tree.get_depth() * 2)))
plot_tree(tree, feature_names=names, class_names=["Cold (21-100)", "Hit (1-20)"],
          filled=True, rounded=True, fontsize=8, proportion=False, ax=ax)
ax.set_title(f"{title}: Decision tree (max_depth={best['depth']})")
fig.tight_layout()
fig.savefig(FIG / "binned_decision_tree.png", dpi=150, bbox_inches="tight")
plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay(cm).plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
ax.set_xticklabels(["Pred 0 (21-100)", "Pred 1 (1-20)"])
ax.set_yticklabels(["Actual 0 (21-100)", "Actual 1 (1-20)"])
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title(f"{title}\nConfusion matrix (test n={len(y_te)})")
fig.tight_layout()
fig.savefig(FIG / "binned_confusion_matrix.png", dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 6))
fi_plot = fi.sort_values()
ax.barh(fi_plot.index, fi_plot.values, color="#4c72b0")
ax.set_xlabel("Gini importance")
ax.set_title(f"{title}: Feature importance")
for i, v in enumerate(fi_plot.values):
    if v > 0:
        ax.text(v + 0.003, i, f"{v:.3f}", va="center", fontsize=8)
ax.set_xlim(0, max(fi_plot.max() * 1.18, 0.05))
fig.tight_layout()
fig.savefig(FIG / "binned_feature_importance.png", dpi=150)
plt.close(fig)

# 每種段數取各自最佳深度的分數，與未分段比較
fig, ax = plt.subplots(figsize=(8, 5))
best_per_k = cv_table.max()
ax.plot(BIN_COUNTS, best_per_k.values, marker="s", color="#ff7f0e",
        label="binned: best CV hit F1 over max_depth 1-20")
for k in BIN_COUNTS:
    ax.annotate(f"depth {int(cv_table[k].idxmax())}", (k, best_per_k[k]),
                textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
ax.axhline(base_best["f1"], color="gray", linestyle="--",
           label=f"not binned (experiment 1, depth {base_best['depth']})")
ax.axvline(best["bins"], color="red", linestyle=":", alpha=0.7, label=f"selected = {best['bins']} bins")
ax.set_xlabel("number of bins")
ax.set_ylabel("5-fold CV hit F1")
ax.set_title("Number of bins vs CV score (train 700 / 5 folds)")
ax.set_xticks(BIN_COUNTS)
ax.margins(y=0.15)
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "binned_cv_score.png", dpi=150)
plt.close(fig)

log("圖檔已輸出：")
for p in sorted(FIG.glob("binned_*.png")):
    log(f"  {p.relative_to(HERE)}")

REPORT.write_text("\n".join(lines), encoding="utf-8")
print(f"\n摘要已寫入: {REPORT}")

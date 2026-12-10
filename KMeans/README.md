# K-means Clustering

## Research Objective 研究目標

本研究使用 K-means 分群，探討歌曲音樂特徵與 Billboard 排名之間的關聯，並觀察不同音樂特徵的群集分布及年度變化。

## Dataset 資料集

- Billboard Year-End Top 100（2011–2020）
- 共 1,000 筆歌曲紀錄，每年 100 筆
- Top 20（1）：第 1–20 名
- Non-Top 20（0）：第 21–100 名
- Training / Testing Split：70% / 30%
- Stratified Random Split
- Random Seed：42

## Data Preprocessing 資料前處理

共選用十二項音樂特徵：

| Features | Preprocessing |
| --- | --- |
| danceability, energy, valence, tempo, acousticness, speechiness, loudness, instrumentalness, liveness, duration | StandardScaler |
| key | One-hot Encoding |
| mode | 保留二元數值 |

完成缺失值、重複紀錄及異常數值檢查後，進行資料切分及特徵前處理，最終共有 23 個維度。

Rank 及 Top 20 標籤不參與分群，僅用於後續結果分析。

## Analysis Methods 分析方法

- Elbow Method and Silhouette Score（K = 2–10）
- K-means Clustering
- PCA Visualization
- Cluster Feature Profile Analysis
- Top 20 Ranking Analysis
- Testing Set Evaluation
- Bootstrap Confidence Interval and Fisher's Exact Test
- Additional Experiment with K = 5
- Yearly Trend Analysis

## Experimental Results 實驗結果

### Model Evaluation

| K | Training Silhouette | Testing Silhouette |
| --- | ---: | ---: |
| 2 | 0.1841 | 0.1706 |
| 5 | 0.1120 | 0.0991 |

選擇 Silhouette Score 最高的 K = 2 作為主要模型，但整體群集分離程度有限。

### Top 20 Analysis

| Dataset | Cluster | Count | Top 20 Ratio |
| --- | --- | ---: | ---: |
| Training | 0 | 491 | 19.14% |
| Training | 1 | 209 | 22.01% |
| Testing | 0 | 194 | 21.13% |
| Testing | 1 | 106 | 17.92% |

Fisher's Exact Test 的訓練集及測試集 p-value 分別為 0.4092 和 0.5487，兩組 Bootstrap 95% Confidence Interval 皆包含 0，因此差異未達統計顯著水準。

## Main Findings 主要發現

- 在連續特徵中，Energy、Loudness、Acousticness 和 Valence 的群集差異最為明顯。
- Cluster 0 具有較高的 Energy、Loudness 及 Valence，而 Cluster 1 具有較高的 Acousticness 及 Speechiness。
- 訓練集與測試集的 Top 20 比例呈現相反趨勢，未發現顯著且穩定的關聯。
- K = 5 能呈現更細緻的音樂特徵組合，但部分小型群集的結果較不穩定。
- 2011–2020 年間，Cluster 0 的比例由 87% 下降至 50%，Cluster 1 則由 13% 增加至 50%。

## Conclusion and Limitations 結論與限制

K-means 適合用於探索歌曲的音樂特徵及年度分布變化，但僅依靠音樂特徵進行分群，可能不足以解釋 Billboard 排名。

本研究僅分析年度前 100 名歌曲，未納入歌手知名度、宣傳等外部因素。此外，特徵尺度、極端值及跨年度重複歌曲也可能影響分析結果。

測試集中有 38 筆紀錄（12.67%）的 Spotify ID 也出現在訓練集中，可能影響模型對未見過歌曲的泛化能力評估。

## Dataset Source 資料來源

[Billboard Year-End Top Songs](https://github.com/Patrick5225/Billboard-Year-End-Top-Songs)

## Implementation 實作環境

Python, Google Colab, scikit-learn, pandas, NumPy, Matplotlib, Seaborn, and SciPy.

## Experimental Results 實驗結果檔案

`results/` 資料夾包含：

- 15 張實驗圖表（PNG）
- 19 個實驗數據檔案（CSV）

內容包含資料前處理、模型評估、群集特徵、統計分析及年度趨勢，方便後續比較與報告製作。

使用 Google Colab 開啟 `.ipynb` 檔案，依序執行所有程式碼區塊即可。

# README

**1. 資料與前處理**

使用 2011–2020 年的 Billboard Year-End Hot 100，共 1,000 筆資料。

將每年前 20 名標記為 Top 20（1），其餘 21–100 名標記為 (0)，並以 `random_state=42` 進行 70/30 Stratified Random Split，得到 700 筆 Development Data 和 300 筆 Test Data。

使用七個 Audio Features：danceability、energy、valence、tempo、acousticness、speechiness、loudness。分群前先使用 StandardScaler 標準化。

**2. DBSCAN 分群**

在 Development Data 上嘗試不同的 `eps` 和 `min_samples`，根據 Silhouette Score 和 Noise Ratio 選擇參數。

最後選擇 `eps=1.75`、`min_samples=5` ，Silhouette Score 約為 0.274。

得到三個 Clusters：

- Cluster 0：654 筆
- Cluster 1：5 筆
- Cluster 2：6 筆
- Noise：35 筆

**3. 分群結果**

Cluster 1 的 Top 20 比例為 40%，Cluster 2 為 33.3%，高於整體平均的 20%。

但兩群分別只有 5 和 6 筆資料，樣本數太少，無法確認這些特徵與高排名有穩定關聯。

而且 93.4% 的 Development Data 都集中在 Cluster 0，代表目前 DBSCAN 沒有找到幾個規模足夠、容易解釋的主要歌曲群組。

**4. 額外的 Feature Comparison**

我也直接比較 Top 20 與 Rank 21–100 的音樂特徵，發現：

- Top 20 的平均 Tempo 較低，約慢 6.50 BPM。
- Top 20 的平均 Valence 較高，差約 0.050。
- 其他五個特徵的平均差異更小。

所有特徵的 Cohen’s d 絕對值都低於 0.24，表示這七個特徵的單獨平均值差異整體不大。

**5. 目前結論**

DBSCAN 有找到少數特殊歌曲群組，但大部分歌曲都被分在同一群，**分群效果不太理想**。

目前也沒有發現能明顯區分 Top 20 和 Rank 21–100 的單一 Audio Feature。

接下來可以比較 K-Means 是否能產生更容易解釋的群組，以及使用 Decision Tree 檢查多個特徵的組合是否有助於區分 Top 20 歌曲。
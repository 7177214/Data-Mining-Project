## K-means Clustering

### Research Objective 研究目標

This study uses K-means to explore the relationship between audio features and Billboard song rankings.

本研究使用 K-means 分群，探討歌曲音樂特徵與 Billboard 排名之間的關聯。

### Dataset 資料集

- Billboard Year-End Top 100 (2011–2020)
- 1,000 song records
- 7 audio features
- Training / Testing split: 70% / 30%
- Random seed: 42

### Analysis Methods 分析方法

- Data Preprocessing and Standardization
- Elbow Method and Silhouette Score
- K-means Clustering
- PCA Visualization
- Cluster Feature Profile Analysis
- Top 20 Ranking Analysis
- Bootstrap and Fisher's Exact Test
- Additional Experiment with K = 5
- Yearly Trend Analysis

### Main Findings 主要發現

- Energy, Loudness, and Acousticness show the largest differences between the two main clusters.
- The Top 20 ratio differences for K = 2 are not statistically significant.
- The proportion of Cluster 0 increases from 14% in 2011 to 52% in 2020.

### Dataset Source 資料來源

https://github.com/Patrick5225/Billboard-Year-End-Top-Songs

### Implementation 實作環境

Python, Google Colab, scikit-learn, pandas, NumPy, Matplotlib, and SciPy.

# 🏪 Telangana PDS Analytics
### Multi-Dimensional Shop Performance Clustering and Anomaly Profiling

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red?style=for-the-badge&logo=streamlit)
![ScikitLearn](https://img.shields.io/badge/ScikitLearn-1.3+-orange?style=for-the-badge&logo=scikit-learn)
![Pandas](https://img.shields.io/badge/Pandas-2.0+-green?style=for-the-badge&logo=pandas)
![Plotly](https://img.shields.io/badge/Plotly-5.17+-purple?style=for-the-badge&logo=plotly)

---

## 📌 Project Overview

The Telangana State Civil Supplies Department manages thousands of Fair Price Shops (FPS) to ensure food security across 33 districts. This project integrates **7.5 years of transactional, card status, and geospatial data** to:

- Segment shops into meaningful **behavioral clusters**
- Detect **anomalous/suspicious shops** that may indicate fraud or ghost beneficiaries
- Visualize insights via an **interactive Streamlit dashboard** with geospatial maps

---

## 🎯 Business Use Cases

| Use Case | Description |
|---|---|
| 🏛️ Policy Impact Analysis | Identifying how "One Nation One Ration Card" changed distribution clusters across urban and rural zones |
| 🔍 Fraud Prevention | Flagging shops with transaction-to-card ratios that deviate significantly from peer clusters |
| 🚛 Logistics Optimization | Identifying Portability Hubs that require higher stock replenishment frequency |

---

## 📁 Project Structure

```
Telangana PDS Analytics/
│
├── Transactions Data/              ← 29 monthly transaction CSVs (2023–2025)
├── card_status/                    ← 30 monthly card status CSVs (2023–2025)
├── shop-status-details_6_2025.csv  ← FPS locations (single file)
│
├── master_df.csv                   ← Merged master dataset (499,648 rows × 53 cols)
├── shop_clusters.csv               ← Shop-level clustered dataset (17,491 shops × 30 cols)
│
├── Telangana PDS Analytics.ipynb   ← Full EDA + Modeling notebook
├── app.py                          ← Streamlit dashboard
└── README.md                       ← This file
```

---

## 📊 Dataset Overview

| Dataset | Files | Total Rows | Key Columns |
|---|---|---|---|
| Transactions | 29 monthly CSVs | 499,648 | shopNo, noOfTrans, riceAfsc, riceFsc, wheat, otherShopTransCnt |
| Card Status | 30 monthly CSVs | 517,516 | shopNo, totalRcs, totalUnits, rcNfsaAay, rcStatePhh |
| FPS Locations | 1 CSV | 17,434 | shopNo, latitude, longitude, fpsType, fpsStatus |

**Join Keys:** `shopNo` + `distCode` + `month` + `year`

---

## ⚙️ Feature Engineering (21 Features)

| Feature | Formula | Purpose |
|---|---|---|
| `utilization_ratio` | noOfTrans / (totalRcs + 1) | How much of entitlement is actually used |
| `portability_rate` | otherShopTransCnt / (noOfTrans + 1) | Non-local customer ratio |
| `rice_wheat_ratio` | totalRice / (wheat + 1) | Commodity intensity |
| `rice_per_trans` | totalRice / (noOfTrans + 1) | Rice per beneficiary visit |
| `trans_volatility` | std(noOfTrans) per shop | Transaction consistency |
| `volatility_index` | trans_volatility / (noOfTrans + 1) | Normalized instability |
| `nfsa_ratio` | totalRcNfsa / (totalRcs + 1) | Central scheme proportion |
| `state_ratio` | totalRcState / (totalRcs + 1) | State scheme proportion |
| `commodity_diversity` | count(commodities > 0) | Number of commodities distributed |
| `trans_growth` | (last - first) / (first + 1) | Shop growth over time |
| `active_months` | count(months) per shop | How long shop has been active |
| `over_serving` | noOfTrans > totalRcs | Serving more than entitled |
| `high_portability_flag` | portability_rate > 0.3 | High non-local traffic |
| `utilization_spike` | utilization_ratio > 1.2 | Over-utilization flag |
| `fraud_score` | sum of all fraud signals | Overall suspicion score |

---

## 🤖 Machine Learning Models

### PCA (Dimensionality Reduction)
- Reduced 15 features to 3 principal components
- **PC1 (39%)** — Shop Size & Volume
- **PC2 (13%)** — Scheme Type (NFSA vs State)
- **PC3 (12%)** — Commodity Mix
- **Total variance explained: 64%**

### KMeans Clustering (K=5)
- Optimal K selected using Elbow Curve + Silhouette Score
- **Silhouette Score: 0.276**

| Cluster | Name | Shops | Key Characteristics |
|---|---|---|---|
| 0 | 🏙️ Urban Portability Hub | 1,869 | High transactions, high portability (62%), high rice |
| 1 | 🌾 Standard Rural Shop | 5,591 | Medium transactions, low portability (16%), stable |
| 2 | ⚠️ Suspicious/Anomalous | 55 | Very high utilization (12x), extreme volatility |
| 3 | 📦 High Volume Urban | 1,137 | Highest transactions (959 avg), highest rice volume |
| 4 | 🏡 Low Volume Stable Rural | 8,839 | Low portability, low volatility, largest group |

### DBSCAN Outlier Detection
- Parameters: **eps=1.5, min_samples=5**
- **770 suspicious shops detected (4.40%)**
- Top suspicious districts: Hyderabad (211), Medchal (131), Ranga Reddy (127)

---

## 📈 Key EDA Findings

1. **Portability Growth** — Steady increase from 2.5M → 3.0M transactions (2023–2025), confirming ONORC policy adoption
2. **Strong Correlation (0.88)** — between entitled RCs and actual transactions for normal shops
3. **Hyderabad leads** rice distribution (20,966 kg avg) — largest urban population
4. **Wheat concentrated** in urban districts only (Hyderabad, Ranga Reddy, Medchal)
5. **December highest** transactions, February lowest — seasonal pattern
6. **51,917 over-serving instances** detected across the dataset

---

## 🚀 Setup & Installation

### Step 1 — Clone the repository
```bash
git clone https://github.com/yourusername/telangana-pds-analytics.git
cd telangana-pds-analytics
```

### Step 2 — Install dependencies
```bash
pip install pandas numpy matplotlib seaborn scikit-learn streamlit plotly folium streamlit-folium jupyterlab
```

### Step 3 — Download Data
Download CSV files from [Telangana Open Data Portal](https://data.telangana.gov.in) and place them in the correct folders.

### Step 4 — Run the Jupyter Notebook
Open `Telangana PDS Analytics.ipynb` and run all cells to:
- Merge the datasets
- Engineer features
- Train clustering models
- Save `master_df.csv` and `shop_clusters.csv`

### Step 5 — Launch the Dashboard
```bash
streamlit run app.py
```
Dashboard opens at: **http://localhost:8501**

---

## 📊 Dashboard Features

| Tab | Features |
|---|---|
| 📊 Overview & Trends | Portability growth, entitlement vs transactions, seasonality, commodity distribution |
| 🗺️ Geospatial Map | Color-coded shop clusters on Telangana map with popups |
| 🤖 Cluster Analysis | Pie chart, radar chart, cluster summary table, district breakdown |
| 🚨 Fraud Detection | Suspicious shop list, district hotspots, downloadable CSV |
| 🔍 Shop Lookup | Search any shop, compare vs cluster average, monthly history |

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Data Processing | Python, Pandas, NumPy |
| Machine Learning | Scikit-Learn (PCA, KMeans, DBSCAN) |
| Visualization | Matplotlib, Seaborn, Plotly |
| Dashboard | Streamlit |
| Geospatial | Folium, streamlit-folium |
| Development | Jupyter Notebook, VS Code |

---

## 📋 Evaluation Metrics

| Metric | Value | Notes |
|---|---|---|
| Silhouette Score | 0.276 | Acceptable for real-world PDS data |
| Elbow Curve | Bend at K=3, chosen K=5 | K=5 gives better business personas |
| DBSCAN Outliers | 4.40% (770 shops) | Realistic fraud detection rate |
| PCA Variance | 64% in 3 components | Good dimensionality reduction |

---

## 👨‍💻 Author

Made with ❤️ as part of a Data Analytics project on Telangana Public Distribution System.

---

## 📄 Data Source

[Telangana Open Data Portal](https://data.telangana.gov.in)
- Transactions Data
- Card Status Data
- FPS Locations Data

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import folium
from streamlit_folium import st_folium
import warnings
warnings.filterwarnings("ignore")

# ── PAGE CONFIG ──────────────────────────────────────────────
st.set_page_config(
    page_title="Telangana PDS Analytics",
    page_icon="🏪",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── CUSTOM CSS ───────────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        font-size: 2.4rem;
        font-weight: 800;
        text-align: center;
        color: #FF6B35;
        letter-spacing: 2px;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        text-align: center;
        color: #888;
        font-size: 0.95rem;
        margin-bottom: 1.5rem;
    }
    .kpi-card {
        background: #1e1e2e;
        border: 1px solid #333;
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
    }
    .kpi-value {
        font-size: 1.9rem;
        font-weight: 700;
        color: #FF6B35;
    }
    .kpi-label {
        font-size: 0.75rem;
        color: #aaa;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
</style>
""", unsafe_allow_html=True)

# ── LOAD DATA ────────────────────────────────────────────────
@st.cache_data
def load_data():
    df      = pd.read_csv(r"C:\Telangana PDS Analytics\master_df.csv")
    shop_df = pd.read_csv(r"C:\Telangana PDS Analytics\shop_clusters.csv")
    df["year"]  = df["year"].astype(int)
    df["month"] = df["month"].astype(int)
    return df, shop_df

df, shop_df = load_data()

# ── CLUSTER CONFIG ───────────────────────────────────────────
cluster_names = {
    0: "🏙️ Urban Portability Hub",
    1: "🌾 Standard Rural Shop",
    2: "⚠️ Suspicious/Anomalous",
    3: "📦 High Volume Urban",
    4: "🏡 Low Volume Stable Rural"
}
cluster_colors = {
    0: "#2196F3",
    1: "#4CAF50",
    2: "#FF9800",
    3: "#E91E63",
    4: "#9C27B0"
}
month_map = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",
             7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"}

# ── SIDEBAR ──────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔧 Filters")
    st.markdown("---")

    all_districts = sorted(df["distName"].dropna().unique())
    selected_districts = st.multiselect(
        "📍 Districts",
        options=all_districts,
        default=all_districts[:5]
    )

    years = sorted(df["year"].unique())
    selected_years = st.multiselect(
        "📅 Years",
        options=years,
        default=years
    )

    selected_clusters = st.multiselect(
        "🎯 Clusters",
        options=list(cluster_names.keys()),
        format_func=lambda x: cluster_names[x],
        default=list(cluster_names.keys())
    )

    st.markdown("---")
    show_outliers = st.toggle("🚨 Highlight Suspicious Shops", value=True)

    st.markdown("---")
    st.markdown("### 🔍 Shop Search")
    shop_search = st.text_input("Enter Shop Number", placeholder="e.g. 1901001")

# ── APPLY FILTERS ────────────────────────────────────────────
filtered_df = df[
    (df["distName"].isin(selected_districts)) &
    (df["year"].isin(selected_years))
]
filtered_shops = shop_df[
    (shop_df["distName"].isin(selected_districts)) &
    (shop_df["cluster"].isin(selected_clusters))
]

# ── HEADER ───────────────────────────────────────────────────
st.markdown('<div class="main-title">🏪 TELANGANA PDS ANALYTICS</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Fair Price Shop Performance Monitoring & Anomaly Detection</div>', unsafe_allow_html=True)

# ── KPI CARDS ────────────────────────────────────────────────
k1, k2, k3, k4, k5 = st.columns(5)

total_shops  = filtered_shops["shopNo"].nunique()
avg_util     = filtered_shops["utilization_ratio"].mean()
suspicious   = (filtered_shops["dbscan_label"] == -1).sum()
total_trans  = filtered_df["noOfTrans"].sum()
avg_port     = filtered_df["otherShopTransCnt"].mean()

with k1:
    st.markdown(f"""<div class="kpi-card">
        <div class="kpi-value">{total_shops:,}</div>
        <div class="kpi-label">Total Shops</div>
    </div>""", unsafe_allow_html=True)
with k2:
    st.markdown(f"""<div class="kpi-card">
        <div class="kpi-value">{avg_util:.1%}</div>
        <div class="kpi-label">Avg Utilization</div>
    </div>""", unsafe_allow_html=True)
with k3:
    st.markdown(f"""<div class="kpi-card">
        <div class="kpi-value" style="color:#FF4444">{suspicious:,}</div>
        <div class="kpi-label">Suspicious Shops</div>
    </div>""", unsafe_allow_html=True)
with k4:
    st.markdown(f"""<div class="kpi-card">
        <div class="kpi-value">{total_trans/1e6:.1f}M</div>
        <div class="kpi-label">Total Transactions</div>
    </div>""", unsafe_allow_html=True)
with k5:
    st.markdown(f"""<div class="kpi-card">
        <div class="kpi-value">{avg_port:.1f}</div>
        <div class="kpi-label">Avg Portability</div>
    </div>""", unsafe_allow_html=True)

st.markdown("---")

# ── TABS ─────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Overview & Trends",
    "🗺️ Geospatial Map",
    "🤖 Cluster Analysis",
    "🚨 Fraud Detection",
    "🔍 Shop Lookup"
])

# ════════════════════════════════════════════════════════════
# TAB 1 — OVERVIEW & TRENDS
# ════════════════════════════════════════════════════════════
with tab1:
    st.subheader("📈 Portability Growth Trend")
    trend = (filtered_df.groupby(["year","month"])["otherShopTransCnt"]
             .sum().reset_index().sort_values(["year","month"]))
    trend["period"] = trend["year"].astype(str) + "-" + trend["month"].astype(str).str.zfill(2)

    fig1 = px.area(trend, x="period", y="otherShopTransCnt",
                   title="Portability Transactions Growth (One Nation One Ration Card)",
                   color_discrete_sequence=["#FF6B35"], template="plotly_dark")
    fig1.update_layout(xaxis_tickangle=-45, height=350,
                       paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0.1)")
    st.plotly_chart(fig1, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("🔗 Entitlement vs Transactions")
        sample = filtered_df.sample(min(3000, len(filtered_df)), random_state=42)
        fig2 = px.scatter(sample, x="totalRcs", y="noOfTrans",
                          color="distName", opacity=0.5,
                          title="Total RCs vs Actual Transactions",
                          template="plotly_dark")
        fig2.update_layout(height=380, paper_bgcolor="rgba(0,0,0,0)",
                           plot_bgcolor="rgba(0,0,0,0.1)", showlegend=False)
        st.plotly_chart(fig2, use_container_width=True)

    with col2:
        st.subheader("📅 Monthly Seasonality")
        seasonal = filtered_df.groupby("month")["noOfTrans"].mean().reset_index()
        seasonal["month_name"] = seasonal["month"].map(month_map)
        fig3 = px.bar(seasonal, x="month_name", y="noOfTrans",
                      title="Avg Transactions by Month",
                      color="noOfTrans", color_continuous_scale="Oranges",
                      template="plotly_dark")
        fig3.update_layout(height=380, paper_bgcolor="rgba(0,0,0,0)",
                           plot_bgcolor="rgba(0,0,0,0.1)", coloraxis_showscale=False)
        st.plotly_chart(fig3, use_container_width=True)

    st.subheader("🌾 Commodity Distribution by District")
    rice_cols = [c for c in ["riceAfsc","riceFsc","riceAap"] if c in filtered_df.columns]
    filtered_df["totalRice"] = filtered_df[rice_cols].sum(axis=1)
    dist_comm = filtered_df.groupby("distName")[["totalRice","wheat"]].mean().reset_index()
    dist_comm = dist_comm.sort_values("totalRice", ascending=False).head(15)

    fig4 = go.Figure()
    fig4.add_trace(go.Bar(name="Rice", x=dist_comm["distName"],
                          y=dist_comm["totalRice"], marker_color="#FF6B35"))
    fig4.add_trace(go.Bar(name="Wheat", x=dist_comm["distName"],
                          y=dist_comm["wheat"], marker_color="#4CAF50"))
    fig4.update_layout(barmode="group", template="plotly_dark", height=380,
                       title="Avg Rice & Wheat — Top 15 Districts",
                       paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0.1)",
                       xaxis_tickangle=-30)
    st.plotly_chart(fig4, use_container_width=True)

# ════════════════════════════════════════════════════════════
# TAB 2 — GEOSPATIAL MAP
# ════════════════════════════════════════════════════════════
with tab2:
    st.subheader("🗺️ Shop Locations — Color Coded by Cluster")

    map_df = filtered_shops.dropna(subset=["latitude","longitude"])
    map_df = map_df[
        (map_df["latitude"].between(15, 20)) &
        (map_df["longitude"].between(77, 82))
    ]
    st.info(f"Showing **{len(map_df):,}** shops on map")

    if len(map_df) > 0:
        m = folium.Map(location=[17.5, 79.0], zoom_start=7,
                       tiles="CartoDB dark_matter")

        folium_colors = {0:"blue", 1:"green", 2:"orange", 3:"red", 4:"purple"}
        plot_df = map_df.sample(min(3000, len(map_df)), random_state=42)

        for _, row in plot_df.iterrows():
            is_outlier = (row.get("dbscan_label", 0) == -1)
            cluster_id = int(row.get("cluster", 0))
            folium.CircleMarker(
                location=[row["latitude"], row["longitude"]],
                radius=6 if is_outlier else 4,
                color="red" if (is_outlier and show_outliers) else folium_colors.get(cluster_id, "gray"),
                fill=True,
                fill_opacity=0.8,
                popup=folium.Popup(
                    f"<b>Shop:</b> {row['shopNo']}<br>"
                    f"<b>District:</b> {row.get('distName','N/A')}<br>"
                    f"<b>Cluster:</b> {cluster_names.get(cluster_id,'Unknown')}<br>"
                    f"<b>Avg Trans:</b> {row.get('avg_trans',0):.0f}<br>"
                    f"{'⚠️ SUSPICIOUS' if is_outlier else '✅ Normal'}",
                    max_width=250
                )
            ).add_to(m)

        st_folium(m, width="100%", height=550)

# ════════════════════════════════════════════════════════════
# TAB 3 — CLUSTER ANALYSIS
# ════════════════════════════════════════════════════════════
with tab3:
    st.subheader("🤖 Shop Behavioral Clusters")

    col1, col2 = st.columns([1, 2])
    with col1:
        cluster_counts = filtered_shops["cluster"].value_counts().reset_index()
        cluster_counts.columns = ["cluster", "count"]
        cluster_counts["name"] = cluster_counts["cluster"].map(cluster_names)
        fig5 = px.pie(cluster_counts, values="count", names="name",
                      color_discrete_sequence=list(cluster_colors.values()),
                      template="plotly_dark", title="Cluster Distribution")
        fig5.update_layout(height=380, paper_bgcolor="rgba(0,0,0,0)", showlegend=False)
        st.plotly_chart(fig5, use_container_width=True)

    with col2:
        profile_cols = ["avg_trans","utilization_ratio","portability_rate",
                        "volatility_index","avg_fraud_score"]
        profile_cols = [c for c in profile_cols if c in filtered_shops.columns]
        cluster_means = filtered_shops.groupby("cluster")[profile_cols].mean()

        fig6 = go.Figure()
        for cluster_id, row in cluster_means.iterrows():
            max_vals = cluster_means.max()
            norm_vals = (row / (max_vals + 1e-9)).values.tolist()
            norm_vals += norm_vals[:1]
            cats = profile_cols + [profile_cols[0]]
            fig6.add_trace(go.Scatterpolar(
                r=norm_vals, theta=cats,
                name=cluster_names.get(cluster_id, f"Cluster {cluster_id}"),
                fill="toself",
                line_color=cluster_colors.get(cluster_id, "white"),
                opacity=0.6
            ))
        fig6.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0,1])),
            template="plotly_dark", height=380,
            paper_bgcolor="rgba(0,0,0,0)",
            title="Cluster Feature Profiles"
        )
        st.plotly_chart(fig6, use_container_width=True)

    st.subheader("📋 Cluster Summary Table")
    summary = filtered_shops.groupby("cluster")[profile_cols].mean().round(3)
    summary["shop_count"] = filtered_shops.groupby("cluster")["shopNo"].count()
    summary.index = [cluster_names.get(i, f"Cluster {i}") for i in summary.index]
    st.dataframe(summary.style.background_gradient(cmap="YlOrRd", axis=0),
                 use_container_width=True)

    st.subheader("🏛️ Cluster Distribution by District")
    dist_cluster = filtered_shops.groupby(["distName","cluster"]).size().reset_index(name="count")
    dist_cluster["cluster_name"] = dist_cluster["cluster"].map(cluster_names)
    fig7 = px.bar(dist_cluster, x="distName", y="count", color="cluster_name",
                  title="Cluster Composition per District",
                  template="plotly_dark", barmode="stack")
    fig7.update_layout(height=420, paper_bgcolor="rgba(0,0,0,0)",
                       plot_bgcolor="rgba(0,0,0,0.1)", xaxis_tickangle=-30)
    st.plotly_chart(fig7, use_container_width=True)

# ════════════════════════════════════════════════════════════
# TAB 4 — FRAUD DETECTION
# ════════════════════════════════════════════════════════════
with tab4:
    st.subheader("🚨 Suspicious Shop Detection")

    outlier_shops = filtered_shops[filtered_shops["dbscan_label"] == -1]
    normal_shops  = filtered_shops[filtered_shops["dbscan_label"] != -1]

    col1, col2, col3 = st.columns(3)
    col1.metric("🚨 Suspicious Shops", f"{len(outlier_shops):,}",
                delta=f"{len(outlier_shops)/len(filtered_shops)*100:.1f}% of total",
                delta_color="inverse")
    col2.metric("✅ Normal Shops", f"{len(normal_shops):,}")
    col3.metric("⚡ Avg Volatility (Outliers)",
                f"{outlier_shops['volatility_index'].mean():.3f}")

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        out_dist = outlier_shops["distName"].value_counts().head(10).reset_index()
        out_dist.columns = ["district","count"]
        fig8 = px.bar(out_dist, x="count", y="district", orientation="h",
                      title="Top Districts by Suspicious Shops",
                      color="count", color_continuous_scale="Reds",
                      template="plotly_dark")
        fig8.update_layout(height=380, paper_bgcolor="rgba(0,0,0,0)",
                           plot_bgcolor="rgba(0,0,0,0.1)", coloraxis_showscale=False)
        st.plotly_chart(fig8, use_container_width=True)

    with col2:
        fig9 = go.Figure()
        fig9.add_trace(go.Box(y=normal_shops["utilization_ratio"],
                              name="Normal", marker_color="#4CAF50", boxmean=True))
        fig9.add_trace(go.Box(y=outlier_shops["utilization_ratio"],
                              name="Suspicious", marker_color="#FF4444", boxmean=True))
        fig9.update_layout(title="Utilization: Normal vs Suspicious",
                           template="plotly_dark", height=380,
                           paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0.1)")
        st.plotly_chart(fig9, use_container_width=True)

    st.subheader("📋 Suspicious Shops List")
    show_cols = ["shopNo","distName","avg_trans","utilization_ratio",
                 "portability_rate","volatility_index","avg_fraud_score"]
    show_cols = [c for c in show_cols if c in outlier_shops.columns]

    st.dataframe(
        outlier_shops[show_cols]
        .sort_values("volatility_index", ascending=False)
        .head(50).reset_index(drop=True)
        .style.format({
            "avg_trans"        : "{:.0f}",
            "utilization_ratio": "{:.3f}",
            "portability_rate" : "{:.3f}",
            "volatility_index" : "{:.3f}",
            "avg_fraud_score"  : "{:.2f}"
        }).background_gradient(subset=["volatility_index"], cmap="Reds"),
        use_container_width=True
    )

    csv = outlier_shops[show_cols].to_csv(index=False)
    st.download_button("⬇️ Download Suspicious Shops CSV",
                       csv, "suspicious_shops.csv", "text/csv")

# ════════════════════════════════════════════════════════════
# TAB 5 — SHOP LOOKUP
# ════════════════════════════════════════════════════════════
with tab5:
    st.subheader("🔍 Individual Shop Lookup")

    if shop_search:
        try:
            shop_id  = int(shop_search)
            shop_row = shop_df[shop_df["shopNo"] == shop_id]

            if len(shop_row) == 0:
                st.error(f"Shop {shop_id} not found!")
            else:
                shop_row   = shop_row.iloc[0]
                cluster_id = int(shop_row.get("cluster", 0))
                is_outlier = shop_row.get("dbscan_label", 0) == -1

                col1, col2 = st.columns([1, 2])
                with col1:
                    st.markdown(f"""
                    ### 🏪 Shop #{shop_id}
                    - 📍 **District:** {shop_row.get('distName','N/A')}
                    - 🎯 **Cluster:** {cluster_names.get(cluster_id,'Unknown')}
                    - 📦 **Avg Transactions:** {shop_row.get('avg_trans',0):.0f}
                    - 📊 **Utilization:** {shop_row.get('utilization_ratio',0):.2%}
                    - 🔀 **Portability Rate:** {shop_row.get('portability_rate',0):.2%}
                    - ⚡ **Volatility:** {shop_row.get('volatility_index',0):.3f}
                    - 🚨 **Status:** {"⚠️ SUSPICIOUS" if is_outlier else "✅ Normal"}
                    """)

                with col2:
                    compare_cols = ["avg_trans","utilization_ratio",
                                    "portability_rate","volatility_index",
                                    "avg_fraud_score"]
                    compare_cols = [c for c in compare_cols if c in shop_df.columns]
                    cluster_avg  = shop_df[shop_df["cluster"] == cluster_id][compare_cols].mean()

                    compare_df = pd.DataFrame({
                        "Metric"     : compare_cols,
                        "This Shop"  : [shop_row.get(c,0) for c in compare_cols],
                        "Cluster Avg": [cluster_avg[c] for c in compare_cols]
                    })
                    compare_df["Difference %"] = (
                        (compare_df["This Shop"] - compare_df["Cluster Avg"]) /
                        (compare_df["Cluster Avg"] + 1e-9) * 100
                    ).round(1)

                    st.dataframe(
                        compare_df.set_index("Metric")
                        .style.format({
                            "This Shop"    : "{:.3f}",
                            "Cluster Avg"  : "{:.3f}",
                            "Difference %" : "{:+.1f}%"
                        }).background_gradient(
                            subset=["Difference %"], cmap="RdYlGn", vmin=-50, vmax=50),
                        use_container_width=True
                    )

                st.subheader("📅 Monthly Transaction History")
                shop_history = df[df["shopNo"] == shop_id].sort_values(["year","month"])
                if len(shop_history) > 0:
                    shop_history["period"] = (shop_history["year"].astype(str) + "-" +
                                              shop_history["month"].astype(str).str.zfill(2))
                    fig10 = px.line(shop_history, x="period", y="noOfTrans",
                                    title=f"Transaction History — Shop {shop_id}",
                                    markers=True, template="plotly_dark",
                                    color_discrete_sequence=["#FF6B35"])
                    fig10.update_layout(height=320, paper_bgcolor="rgba(0,0,0,0)",
                                        plot_bgcolor="rgba(0,0,0,0.1)", xaxis_tickangle=-30)
                    st.plotly_chart(fig10, use_container_width=True)
        except ValueError:
            st.error("Please enter a valid numeric shop number.")
    else:
        st.info("👈 Enter a Shop Number in the sidebar to view its details!")

# ── FOOTER ───────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center; color:#555; font-size:0.8rem;">
    Telangana PDS Analytics | Data Source: Telangana Open Data Portal | Built with Streamlit
</div>
""", unsafe_allow_html=True)
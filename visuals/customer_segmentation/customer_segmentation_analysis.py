"""
Customer Segmentation Analysis for DS4BC FHK Dataset
=====================================================
This script performs comprehensive customer segmentation on donation data
using RFM analysis and K-Means clustering.

Dataset: Customer donation records from 2015-2019
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

# Set style for beautiful visualizations
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 11
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12

# ============================================================
# 1. DATA LOADING & PREPARATION
# ============================================================
print("="*60)
print("LOADING DATA")
print("="*60)

df = pd.read_csv('Customer Segmentation Test DS4BC FHK_Dataset.csv', sep=';', decimal=',')

# Parse dates
date_cols = ['LastPaymentDate', 'PenultimatePaymentDate', 'Date of Birth']
for col in date_cols:
    df[col] = pd.to_datetime(df[col], format='%d.%m.%Y', errors='coerce')

# Reference date for recency calculation (end of observation period)
REF_DATE = pd.Timestamp('2019-12-31')

# ============================================================
# 2. FEATURE ENGINEERING
# ============================================================
print("\n" + "="*60)
print("FEATURE ENGINEERING")
print("="*60)

# RFM Features
df['Recency'] = (REF_DATE - df['LastPaymentDate']).dt.days
df['Frequency'] = df[['COUNT2015', 'COUNT2016', 'COUNT2017', 'COUNT2018', 'COUNT2019']].sum(axis=1)
df['Monetary'] = df[['SUM2015', 'SUM2016', 'SUM2017', 'SUM2018', 'SUM2019']].sum(axis=1)

# Additional derived features
df['Avg_Donation'] = df['Monetary'] / df['Frequency']
df['Active_Years'] = (df[['COUNT2015', 'COUNT2016', 'COUNT2017', 'COUNT2018', 'COUNT2019']] > 0).sum(axis=1)
df['Total_Merch'] = df[['MERCHANDISE2015', 'MERCHANDISE2016', 'MERCHANDIESE2017', 'MERCHANDIESE2018', 'MERCHANDISE2019']].sum(axis=1)
df['Merch_Buyer'] = (df['Total_Merch'] > 0).astype(int)

# Age calculation
df['Age'] = (REF_DATE - df['Date of Birth']).dt.days / 365.25

# Recency per year (for trend analysis)
for year in range(2015, 2020):
    count_col = f'COUNT{year}'
    sum_col = f'SUM{year}'
    if year == 2017:
        merch_col = 'MERCHANDIESE2017'
    elif year == 2018:
        merch_col = 'MERCHANDIESE2018'
    else:
        merch_col = f'MERCHANDISE{year}'
    
    df[f'Recency_{year}'] = (REF_DATE - df['LastPaymentDate']).dt.days  # Same for all, but could use penultimate
    df[f'Avg_Donation_{year}'] = df[sum_col] / df[count_col].replace(0, np.nan)

# Donation trend (slope of donations over years)
years = [2015, 2016, 2017, 2018, 2019]
sum_cols = [f'SUM{y}' for y in years]
df['Donation_Trend'] = df[sum_cols].apply(lambda x: np.polyfit(years, x, 1)[0] if x.sum() > 0 else 0, axis=1)

# Frequency trend
count_cols = [f'COUNT{y}' for y in years]
df['Frequency_Trend'] = df[count_cols].apply(lambda x: np.polyfit(years, x, 1)[0] if x.sum() > 0 else 0, axis=1)

# Consistency score (how many years active / max possible)
df['Consistency_Score'] = df['Active_Years'] / 5

# Lifetime Value proxy (monetary * consistency)
df['LTV_Proxy'] = df['Monetary'] * df['Consistency_Score']

# Postcode region (first digit for Austrian postcodes)
df['Postcode_Region'] = df['Postcode'].astype(str).str[0].replace({'n': 'Unknown', '0': 'Unknown'})

print(f"Dataset shape: {df.shape}")
print(f"Features created: Recency, Frequency, Monetary, Avg_Donation, Active_Years,")
print(f"  Total_Merch, Merch_Buyer, Age, Donation_Trend, Frequency_Trend,")
print(f"  Consistency_Score, LTV_Proxy, Postcode_Region")

# ============================================================
# 3. EXPLORATORY DATA ANALYSIS
# ============================================================
print("\n" + "="*60)
print("EXPLORATORY DATA ANALYSIS")
print("="*60)

# Create figure for EDA
fig = plt.figure(figsize=(20, 24))

# 1. Gender distribution
ax1 = plt.subplot(4, 3, 1)
gender_counts = df['Gender'].value_counts()
colors = ['#ff9999', '#66b3ff', '#99ff99']
wedges, texts, autotexts = ax1.pie(gender_counts.values, labels=gender_counts.index, 
                                    autopct='%1.1f%%', colors=colors, startangle=90)
ax1.set_title('Gender Distribution', fontweight='bold')

# 2. Age distribution
ax2 = plt.subplot(4, 3, 2)
age_data = df['Age'].dropna()
ax2.hist(age_data, bins=50, edgecolor='black', alpha=0.7, color='#4c72b0')
ax2.axvline(age_data.mean(), color='red', linestyle='--', label=f'Mean: {age_data.mean():.1f}')
ax2.axvline(age_data.median(), color='green', linestyle='--', label=f'Median: {age_data.median():.1f}')
ax2.set_xlabel('Age')
ax2.set_ylabel('Count')
ax2.set_title('Age Distribution', fontweight='bold')
ax2.legend()

# 3. Recency distribution
ax3 = plt.subplot(4, 3, 3)
ax3.hist(df['Recency'], bins=50, edgecolor='black', alpha=0.7, color='#dd8452')
ax3.set_xlabel('Days Since Last Donation')
ax3.set_ylabel('Count')
ax3.set_title('Recency Distribution', fontweight='bold')
ax3.set_xlim(0, 2000)

# 4. Frequency distribution
ax4 = plt.subplot(4, 3, 4)
ax4.hist(df['Frequency'], bins=50, edgecolor='black', alpha=0.7, color='#55a868')
ax4.set_xlabel('Total Donation Count')
ax4.set_ylabel('Count')
ax4.set_title('Frequency Distribution', fontweight='bold')
ax4.set_xlim(0, 50)

# 5. Monetary distribution
ax5 = plt.subplot(4, 3, 5)
ax5.hist(df['Monetary'], bins=50, edgecolor='black', alpha=0.7, color='#c44e52')
ax5.set_xlabel('Total Donation Amount (€)')
ax5.set_ylabel('Count')
ax5.set_title('Monetary Distribution', fontweight='bold')
ax5.set_xlim(0, 1000)

# 6. Active Years distribution
ax6 = plt.subplot(4, 3, 6)
active_counts = df['Active_Years'].value_counts().sort_index()
ax6.bar(active_counts.index, active_counts.values, color='#8172b3', edgecolor='black', alpha=0.7)
ax6.set_xlabel('Active Years')
ax6.set_ylabel('Count')
ax6.set_title('Number of Active Years', fontweight='bold')

# 7. Average Donation distribution
ax7 = plt.subplot(4, 3, 7)
avg_don = df['Avg_Donation'].clip(upper=200)  # Clip for visualization
ax7.hist(avg_don, bins=50, edgecolor='black', alpha=0.7, color='#937860')
ax7.set_xlabel('Average Donation (€)')
ax7.set_ylabel('Count')
ax7.set_title('Average Donation Amount (clipped at 200)', fontweight='bold')

# 8. Merchandise buyer
ax8 = plt.subplot(4, 3, 8)
merch_counts = df['Merch_Buyer'].value_counts()
ax8.bar(['Non-Buyer', 'Buyer'], merch_counts.values, color=['#e0e0e0', '#4c72b0'], edgecolor='black', alpha=0.7)
ax8.set_ylabel('Count')
ax8.set_title('Merchandise Buyers', fontweight='bold')
for i, v in enumerate(merch_counts.values):
    ax8.text(i, v + 1000, f'{v:,} ({v/len(df)*100:.1f}%)', ha='center', fontweight='bold')

# 9. Donation trend
ax9 = plt.subplot(4, 3, 9)
trend_data = df['Donation_Trend'].clip(-500, 500)
ax9.hist(trend_data, bins=50, edgecolor='black', alpha=0.7, color='#da8bc3')
ax9.axvline(0, color='black', linestyle='-', alpha=0.3)
ax9.set_xlabel('Yearly Donation Trend (€/year)')
ax9.set_ylabel('Count')
ax9.set_title('Donation Amount Trend', fontweight='bold')

# 10. Consistency Score
ax10 = plt.subplot(4, 3, 10)
ax10.hist(df['Consistency_Score'], bins=6, edgecolor='black', alpha=0.7, color='#8c8c8c')
ax10.set_xlabel('Consistency Score (Active Years / 5)')
ax10.set_ylabel('Count')
ax10.set_title('Donation Consistency', fontweight='bold')
ax10.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])

# 11. Postcode Region
ax11 = plt.subplot(4, 3, 11)
region_counts = df['Postcode_Region'].value_counts().head(10)
region_counts.plot(kind='barh', ax=ax11, color='#e7969c', edgecolor='black')
ax11.set_xlabel('Count')
ax11.set_title('Top 10 Postcode Regions', fontweight='bold')
ax11.invert_yaxis()

# 12. Correlation heatmap of RFM + derived features
ax12 = plt.subplot(4, 3, 12)
corr_features = ['Recency', 'Frequency', 'Monetary', 'Avg_Donation', 'Active_Years', 
                 'Age', 'Donation_Trend', 'Consistency_Score', 'LTV_Proxy']
corr_data = df[corr_features].dropna().corr()
sns.heatmap(corr_data, annot=True, fmt='.2f', cmap='RdBu_r', center=0, 
            square=True, ax=ax12, cbar_kws={'shrink': 0.8})
ax12.set_title('Feature Correlation Matrix', fontweight='bold')

plt.tight_layout()
plt.savefig('eda_overview.png', dpi=150, bbox_inches='tight')
plt.close()

print("EDA visualizations saved to 'eda_overview.png'")

# Print key statistics
print(f"\nKey Statistics:")
print(f"  Total customers: {len(df):,}")
print(f"  Gender: Female={gender_counts.get('female', 0):,}, Male={gender_counts.get('male', 0):,}, Family={gender_counts.get('family', 0):,}")
print(f"  Age (mean): {df['Age'].mean():.1f} years")
print(f"  Recency (median): {df['Recency'].median():.0f} days")
print(f"  Frequency (median): {df['Frequency'].median():.0f} donations")
print(f"  Monetary (median): €{df['Monetary'].median():.2f}")
print(f"  Active 5 years: {(df['Active_Years']==5).sum():,} ({(df['Active_Years']==5).mean()*100:.1f}%)")
print(f"  Merch buyers: {df['Merch_Buyer'].sum():,} ({df['Merch_Buyer'].mean()*100:.1f}%)")

# ============================================================
# 4. RFM SEGMENTATION
# ============================================================
print("\n" + "="*60)
print("RFM SEGMENTATION")
print("="*60)

# Create RFM scores using quintiles (1-5, where 5 is best for Frequency/Monetary, 1 is best for Recency)
rfm_df = df[['Customer Number', 'Recency', 'Frequency', 'Monetary']].copy()

# Recency: lower is better (more recent) -> invert scoring
rfm_df['R_Score'] = pd.qcut(rfm_df['Recency'], q=5, labels=[5,4,3,2,1], duplicates='drop')
# Frequency: higher is better
rfm_df['F_Score'] = pd.qcut(rfm_df['Frequency'].rank(method='first'), q=5, labels=[1,2,3,4,5], duplicates='drop')
# Monetary: higher is better
rfm_df['M_Score'] = pd.qcut(rfm_df['Monetary'].rank(method='first'), q=5, labels=[1,2,3,4,5], duplicates='drop')

# Convert to numeric
rfm_df['R_Score'] = rfm_df['R_Score'].astype(int)
rfm_df['F_Score'] = rfm_df['F_Score'].astype(int)
rfm_df['M_Score'] = rfm_df['M_Score'].astype(int)

# RFM Combined Score
rfm_df['RFM_Score'] = rfm_df['R_Score'] + rfm_df['F_Score'] + rfm_df['M_Score']
rfm_df['RFM_Group'] = rfm_df['R_Score'].astype(str) + rfm_df['F_Score'].astype(str) + rfm_df['M_Score'].astype(str)

# Define RFM Segments based on score combinations
def assign_rfm_segment(row):
    r, f, m = row['R_Score'], row['F_Score'], row['M_Score']
    
    if r >= 4 and f >= 4 and m >= 4:
        return 'Champions'
    elif r >= 3 and f >= 4 and m >= 4:
        return 'Loyal Customers'
    elif r >= 4 and f <= 2 and m >= 3:
        return 'Potential Loyalists'
    elif r >= 4 and f <= 2 and m <= 2:
        return 'New Customers'
    elif r <= 2 and f >= 3 and m >= 3:
        return 'At Risk'
    elif r <= 2 and f >= 4 and m >= 4:
        return 'Cannot Lose Them'
    elif r <= 2 and f <= 2 and m <= 2:
        return 'Lost'
    elif r >= 3 and f >= 3 and m <= 2:
        return 'Promising'
    elif r >= 3 and f <= 2 and m >= 3:
        return 'Need Attention'
    else:
        return 'Others'

rfm_df['RFM_Segment'] = rfm_df.apply(assign_rfm_segment, axis=1)

# Merge back to main dataframe
df = df.merge(rfm_df[['Customer Number', 'R_Score', 'F_Score', 'M_Score', 'RFM_Score', 'RFM_Group', 'RFM_Segment']], 
              on='Customer Number', how='left')

# RFM Segment Analysis
segment_stats = df.groupby('RFM_Segment').agg(
    Count=('Customer Number', 'count'),
    Avg_Recency=('Recency', 'mean'),
    Avg_Frequency=('Frequency', 'mean'),
    Avg_Monetary=('Monetary', 'mean'),
    Avg_Age=('Age', 'mean'),
    Pct_Female=('Gender', lambda x: (x=='female').mean()*100),
    Pct_Merch=('Merch_Buyer', 'mean'),
    Total_Revenue=('Monetary', 'sum')
).round(2)

segment_stats['Pct_of_Customers'] = (segment_stats['Count'] / len(df) * 100).round(1)
segment_stats['Pct_of_Revenue'] = (segment_stats['Total_Revenue'] / df['Monetary'].sum() * 100).round(1)
segment_stats = segment_stats.sort_values('Total_Revenue', ascending=False)

print("\nRFM Segment Summary:")
print(segment_stats[['Count', 'Pct_of_Customers', 'Avg_Recency', 'Avg_Frequency', 
                      'Avg_Monetary', 'Avg_Age', 'Pct_Female', 'Pct_Merch', 
                      'Pct_of_Revenue']].to_string())

# RFM Visualization
fig, axes = plt.subplots(2, 3, figsize=(18, 12))

# 1. Segment size
ax = axes[0, 0]
seg_order = segment_stats.index
colors_seg = plt.cm.Set3(np.linspace(0, 1, len(seg_order)))
bars = ax.barh(range(len(seg_order)), segment_stats.loc[seg_order, 'Count'], color=colors_seg, edgecolor='black')
ax.set_yticks(range(len(seg_order)))
ax.set_yticklabels(seg_order)
ax.set_xlabel('Number of Customers')
ax.set_title('RFM Segment Sizes', fontweight='bold')
for i, (idx, row) in enumerate(segment_stats.loc[seg_order].iterrows()):
    ax.text(row['Count'] + 1000, i, f"{row['Count']:,} ({row['Pct_of_Customers']:.1f}%)", va='center', fontsize=9)

# 2. Segment revenue contribution
ax = axes[0, 1]
bars = ax.barh(range(len(seg_order)), segment_stats.loc[seg_order, 'Pct_of_Revenue'], color=colors_seg, edgecolor='black')
ax.set_yticks(range(len(seg_order)))
ax.set_yticklabels(seg_order)
ax.set_xlabel('% of Total Revenue')
ax.set_title('Revenue Contribution by Segment', fontweight='bold')
for i, (idx, row) in enumerate(segment_stats.loc[seg_order].iterrows()):
    ax.text(row['Pct_of_Revenue'] + 0.5, i, f"{row['Pct_of_Revenue']:.1f}%", va='center', fontsize=9)

# 3. RFM Score heatmap by segment
ax = axes[0, 2]
rfm_heatmap = segment_stats.loc[seg_order, ['Avg_Recency', 'Avg_Frequency', 'Avg_Monetary']].copy()
# Normalize for heatmap
rfm_norm = (rfm_heatmap - rfm_heatmap.min()) / (rfm_heatmap.max() - rfm_heatmap.min())
sns.heatmap(rfm_norm, annot=rfm_heatmap, fmt='.0f', cmap='RdYlGn', ax=ax, cbar=False)
ax.set_title('RFM Metrics by Segment (Normalized)', fontweight='bold')

# 4. Age distribution by segment
ax = axes[1, 0]
age_by_seg = df.groupby('RFM_Segment')['Age'].apply(list)
ax.boxplot([age_by_seg[seg] for seg in seg_order], labels=seg_order, vert=False)
ax.set_xlabel('Age')
ax.set_title('Age Distribution by RFM Segment', fontweight='bold')

# 5. Gender composition
ax = axes[1, 1]
gender_seg = df.groupby('RFM_Segment')['Gender'].value_counts(normalize=True).unstack(fill_value=0)
gender_seg = gender_seg.loc[seg_order]
gender_seg.plot(kind='barh', stacked=True, ax=ax, color=['#ff9999', '#66b3ff', '#99ff99'])
ax.set_xlabel('Proportion')
ax.set_title('Gender Composition by RFM Segment', fontweight='bold')
ax.legend(title='Gender')

# 6. Merchandise buyer rate
ax = axes[1, 2]
bars = ax.barh(range(len(seg_order)), segment_stats.loc[seg_order, 'Pct_Merch'] * 100, color=colors_seg, edgecolor='black')
ax.set_yticks(range(len(seg_order)))
ax.set_yticklabels(seg_order)
ax.set_xlabel('% Merchandise Buyers')
ax.set_title('Merchandise Purchase Rate by Segment', fontweight='bold')
for i, (idx, row) in enumerate(segment_stats.loc[seg_order].iterrows()):
    ax.text(row['Pct_Merch'] * 100 + 0.5, i, f"{row['Pct_Merch']*100:.1f}%", va='center', fontsize=9)

plt.tight_layout()
plt.savefig('rfm_segmentation.png', dpi=150, bbox_inches='tight')
plt.close()

print("RFM segmentation visualizations saved to 'rfm_segmentation.png'")

# ============================================================
# 5. K-MEANS CLUSTERING
# ============================================================
print("\n" + "="*60)
print("K-MEANS CLUSTERING")
print("="*60)

# Prepare features for clustering - use log-transformed monetary features to handle outliers
cluster_features = ['Recency', 'Frequency', 'Monetary', 'Avg_Donation', 'Active_Years', 
                    'Consistency_Score', 'Donation_Trend', 'Frequency_Trend', 'Age', 'Merch_Buyer']

# Filter complete cases
cluster_data = df[cluster_features].dropna().copy()
print(f"Clustering data shape (complete cases): {cluster_data.shape}")

# Log-transform monetary features to reduce outlier impact
cluster_data_log = cluster_data.copy()
for col in ['Monetary', 'Avg_Donation']:
    cluster_data_log[col] = np.log1p(cluster_data_log[col])  # log(1+x) to handle zeros
# For Donation_Trend which can be negative, use a different approach: clip and scale
cluster_data_log['Donation_Trend'] = np.clip(cluster_data_log['Donation_Trend'], -1000, 1000)

# Scale features using RobustScaler (less sensitive to outliers)
scaler = RobustScaler()
cluster_scaled = scaler.fit_transform(cluster_data_log)
cluster_scaled_df = pd.DataFrame(cluster_scaled, columns=cluster_features, index=cluster_data.index)

# Determine optimal K using Elbow method and Silhouette Score
# Use a sample for faster computation and to avoid memory issues
sample_size = min(50000, len(cluster_scaled))
sample_idx = np.random.choice(len(cluster_scaled), sample_size, replace=False)
cluster_sample = cluster_scaled[sample_idx]

print("\nFinding optimal number of clusters...")
inertias = []
silhouettes = []
K_range = range(2, 11)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(cluster_sample)
    inertias.append(kmeans.inertia_)
    # Calculate silhouette on sample
    if len(np.unique(kmeans.labels_)) > 1:
        sil = silhouette_score(cluster_sample, kmeans.labels_, random_state=42)
        silhouettes.append(sil)
    else:
        silhouettes.append(None)
    print(f"  K={k}: Inertia={kmeans.inertia_:.0f}, Silhouette={silhouettes[-1]:.4f}" if silhouettes[-1] else f"  K={k}: Inertia={kmeans.inertia_:.0f}")

# Plot elbow and silhouette
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
ax1.plot(K_range, inertias, 'bo-', markersize=8)
ax1.set_xlabel('Number of Clusters (K)')
ax1.set_ylabel('Inertia')
ax1.set_title('Elbow Method for Optimal K', fontweight='bold')
ax1.grid(True, alpha=0.3)

ax2.plot(list(K_range)[1:], silhouettes[1:], 'ro-', markersize=8)
ax2.set_xlabel('Number of Clusters (K)')
ax2.set_ylabel('Silhouette Score')
ax2.set_title('Silhouette Score for Optimal K', fontweight='bold')
ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('kmeans_optimal_k.png', dpi=150, bbox_inches='tight')
plt.close()

# Based on elbow and silhouette, choose K=5 or K=6
# Let's use K=5 for interpretability (matching RFM segments roughly)
OPTIMAL_K = 5
print(f"\nSelected K = {OPTIMAL_K}")

# Fit final K-Means model on full data
kmeans = KMeans(n_clusters=OPTIMAL_K, random_state=42, n_init=20)
cluster_labels = kmeans.fit_predict(cluster_scaled)

# Add cluster labels to main dataframe
df.loc[cluster_data.index, 'KMeans_Cluster'] = cluster_labels

# Verify we have all clusters
unique_clusters = np.unique(cluster_labels)
print(f"Actual clusters found: {unique_clusters}")
if len(unique_clusters) < OPTIMAL_K:
    print("WARNING: Some clusters are empty! Adjusting...")
    OPTIMAL_K = len(unique_clusters)

# Analyze clusters
cluster_stats = df.groupby('KMeans_Cluster').agg(
    Count=('Customer Number', 'count'),
    Avg_Recency=('Recency', 'mean'),
    Avg_Frequency=('Frequency', 'mean'),
    Avg_Monetary=('Monetary', 'mean'),
    Avg_AvgDonation=('Avg_Donation', 'mean'),
    Avg_ActiveYears=('Active_Years', 'mean'),
    Avg_Consistency=('Consistency_Score', 'mean'),
    Avg_Trend=('Donation_Trend', 'mean'),
    Avg_Age=('Age', 'mean'),
    Pct_Female=('Gender', lambda x: (x=='female').mean()*100),
    Pct_Merch=('Merch_Buyer', 'mean'),
    Total_Revenue=('Monetary', 'sum')
).round(2)

cluster_stats['Pct_of_Customers'] = (cluster_stats['Count'] / len(df) * 100).round(1)
cluster_stats['Pct_of_Revenue'] = (cluster_stats['Total_Revenue'] / df['Monetary'].sum() * 100).round(1)

# Name clusters based on characteristics
cluster_names = {}
for idx, row in cluster_stats.iterrows():
    if row['Avg_Recency'] < 100 and row['Avg_Frequency'] > 10 and row['Avg_Monetary'] > 200:
        cluster_names[idx] = 'High-Value Loyalists'
    elif row['Avg_Recency'] < 200 and row['Avg_Frequency'] > 5 and row['Avg_Monetary'] > 100:
        cluster_names[idx] = 'Regular Donors'
    elif row['Avg_Recency'] > 500 and row['Avg_Frequency'] < 3:
        cluster_names[idx] = 'Lapsed/Inactive'
    elif row['Avg_Recency'] < 200 and row['Avg_Frequency'] < 3 and row['Avg_Monetary'] < 50:
        cluster_names[idx] = 'Occasional/Low-Value'
    elif row['Avg_Trend'] > 50:
        cluster_names[idx] = 'Growing Donors'
    else:
        cluster_names[idx] = f'Cluster_{idx}'

cluster_stats['Segment_Name'] = cluster_stats.index.map(cluster_names)
print("\nK-Means Cluster Summary:")
print(cluster_stats[['Count', 'Pct_of_Customers', 'Segment_Name', 'Avg_Recency', 'Avg_Frequency', 
                      'Avg_Monetary', 'Avg_Age', 'Pct_Female', 'Pct_Merch', 
                      'Pct_of_Revenue']].to_string())

# K-Means Visualizations
fig, axes = plt.subplots(2, 3, figsize=(18, 12))

# 1. Cluster sizes
ax = axes[0, 0]
cluster_order = cluster_stats.sort_values('Count', ascending=False).index
colors_clust = plt.cm.Set2(np.linspace(0, 1, len(cluster_order)))
bars = ax.barh(range(len(cluster_order)), cluster_stats.loc[cluster_order, 'Count'], color=colors_clust, edgecolor='black')
ax.set_yticks(range(len(cluster_order)))
ax.set_yticklabels([cluster_stats.loc[i, 'Segment_Name'] for i in cluster_order])
ax.set_xlabel('Number of Customers')
ax.set_title('K-Means Cluster Sizes', fontweight='bold')
for i, idx in enumerate(cluster_order):
    row = cluster_stats.loc[idx]
    ax.text(row['Count'] + 1000, i, f"{row['Count']:,} ({row['Pct_of_Customers']:.1f}%)", va='center', fontsize=9)

# 2. Revenue contribution
ax = axes[0, 1]
bars = ax.barh(range(len(cluster_order)), cluster_stats.loc[cluster_order, 'Pct_of_Revenue'], color=colors_clust, edgecolor='black')
ax.set_yticks(range(len(cluster_order)))
ax.set_yticklabels([cluster_stats.loc[i, 'Segment_Name'] for i in cluster_order])
ax.set_xlabel('% of Total Revenue')
ax.set_title('Revenue Contribution by K-Means Cluster', fontweight='bold')
for i, idx in enumerate(cluster_order):
    row = cluster_stats.loc[idx]
    ax.text(row['Pct_of_Revenue'] + 0.5, i, f"{row['Pct_of_Revenue']:.1f}%", va='center', fontsize=9)

# 3. 3D visualization using PCA
ax = axes[0, 2]
pca = PCA(n_components=2)
pca_result = pca.fit_transform(cluster_scaled)
scatter = ax.scatter(pca_result[:, 0], pca_result[:, 1], c=cluster_labels, cmap='Set2', alpha=0.6, s=10)
ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
ax.set_title('K-Means Clusters (PCA Projection)', fontweight='bold')
plt.colorbar(scatter, ax=ax, label='Cluster')

# 4. Feature profiles (radar chart style - using heatmap)
ax = axes[1, 0]
profile_features = ['Avg_Recency', 'Avg_Frequency', 'Avg_Monetary', 'Avg_ActiveYears', 'Avg_Consistency', 'Avg_Age']
profile_data = cluster_stats.loc[cluster_order, profile_features].copy()
# Normalize each feature to 0-1 for comparison
profile_norm = (profile_data - profile_data.min()) / (profile_data.max() - profile_data.min())
sns.heatmap(profile_norm.T, annot=profile_data.T, fmt='.1f', cmap='RdYlBu_r', 
            ax=ax, cbar_kws={'label': 'Normalized Value'}, 
            xticklabels=[cluster_stats.loc[i, 'Segment_Name'] for i in cluster_order])
ax.set_title('Cluster Feature Profiles (Normalized)', fontweight='bold')

# 5. Recency vs Frequency colored by cluster
ax = axes[1, 1]
for clust in cluster_order:
    clust_data = df[df['KMeans_Cluster'] == clust]
    ax.scatter(clust_data['Recency'], clust_data['Frequency'], 
               alpha=0.3, s=10, label=cluster_stats.loc[clust, 'Segment_Name'], 
               color=colors_clust[list(cluster_order).index(clust)])
ax.set_xlabel('Recency (days)')
ax.set_ylabel('Frequency')
ax.set_title('Recency vs Frequency by Cluster', fontweight='bold')
ax.set_xlim(0, 1500)
ax.set_ylim(0, 30)
ax.legend(fontsize=8)

# 6. Monetary vs Frequency
ax = axes[1, 2]
for clust in cluster_order:
    clust_data = df[df['KMeans_Cluster'] == clust]
    ax.scatter(clust_data['Frequency'], clust_data['Monetary'], 
               alpha=0.3, s=10, label=cluster_stats.loc[clust, 'Segment_Name'],
               color=colors_clust[list(cluster_order).index(clust)])
ax.set_xlabel('Frequency')
ax.set_ylabel('Monetary (€)')
ax.set_title('Frequency vs Monetary by Cluster', fontweight='bold')
ax.set_xlim(0, 30)
ax.set_ylim(0, 1000)
ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig('kmeans_segmentation.png', dpi=150, bbox_inches='tight')
plt.close()

print("K-Means segmentation visualizations saved to 'kmeans_segmentation.png'")

# ============================================================
# 6. COMPARISON: RFM vs K-MEANS
# ============================================================
print("\n" + "="*60)
print("COMPARISON: RFM vs K-MEANS")
print("="*60)

# Cross-tabulation of RFM segments vs K-Means clusters
comparison_df = df.dropna(subset=['RFM_Segment', 'KMeans_Cluster']).copy()
comparison_df['KMeans_Segment_Name'] = comparison_df['KMeans_Cluster'].map(cluster_names)

crosstab = pd.crosstab(comparison_df['RFM_Segment'], comparison_df['KMeans_Segment_Name'], 
                       normalize='index') * 100

print("\nCross-tabulation (RFM Segment rows, K-Means Cluster columns) - Row %:")
print(crosstab.round(1).to_string())

# Visualize comparison
fig, axes = plt.subplots(1, 2, figsize=(16, 7))

# Heatmap of overlap
ax = axes[0]
sns.heatmap(crosstab, annot=True, fmt='.1f', cmap='Blues', ax=ax, cbar_kws={'label': 'Row %'})
ax.set_title('RFM Segments vs K-Means Clusters Overlap (% of RFM Segment)', fontweight='bold')
ax.set_xlabel('K-Means Cluster')
ax.set_ylabel('RFM Segment')

# Sankey-like comparison: segment sizes
ax = axes[1]
rfm_sizes = df['RFM_Segment'].value_counts().sort_index()
km_sizes = comparison_df['KMeans_Segment_Name'].value_counts().sort_index()

x_rfm = [0] * len(rfm_sizes)
x_km = [1] * len(km_sizes)
y_rfm = np.cumsum([0] + list(rfm_sizes.values))[:-1] + rfm_sizes.values / 2
y_km = np.cumsum([0] + list(km_sizes.values))[:-1] + km_sizes.values / 2

colors_rfm = plt.cm.Set3(np.linspace(0, 1, len(rfm_sizes)))
colors_km = plt.cm.Set2(np.linspace(0, 1, len(km_sizes)))

for i, (seg, size) in enumerate(rfm_sizes.items()):
    ax.barh(y_rfm[i], 0.4, left=0, height=size, color=colors_rfm[i], alpha=0.7, edgecolor='black')
    ax.text(0.2, y_rfm[i], f'{seg}\n{size:,}', ha='center', va='center', fontsize=8)

for i, (seg, size) in enumerate(km_sizes.items()):
    ax.barh(y_km[i], 0.4, left=0.6, height=size, color=colors_km[i], alpha=0.7, edgecolor='black')
    ax.text(0.8, y_km[i], f'{seg}\n{size:,}', ha='center', va='center', fontsize=8)

ax.set_xlim(-0.1, 1.1)
ax.set_xticks([0.2, 0.8])
ax.set_xticklabels(['RFM Segments', 'K-Means Clusters'])
ax.set_ylabel('Customer Count (cumulative)')
ax.set_title('Segment Size Comparison', fontweight='bold')

plt.tight_layout()
plt.savefig('rfm_vs_kmeans_comparison.png', dpi=150, bbox_inches='tight')
plt.close()

print("Comparison visualizations saved to 'rfm_vs_kmeans_comparison.png'")

# ============================================================
# 7. TEMPORAL ANALYSIS & TRENDS
# ============================================================
print("\n" + "="*60)
print("TEMPORAL ANALYSIS")
print("="*60)

# Yearly donation trends by segment
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 1. Total donations per year
ax = axes[0, 0]
yearly_totals = df[[f'SUM{y}' for y in years]].sum()
yearly_counts = df[[f'COUNT{y}' for y in years]].sum()
ax.bar(years, yearly_totals.values, color='#4c72b0', alpha=0.7, edgecolor='black', label='Total Amount (€)')
ax.set_ylabel('Total Donation Amount (€)', color='#4c72b0')
ax.set_title('Yearly Donation Volume', fontweight='bold')
ax2 = ax.twinx()
ax2.plot(years, yearly_counts.values, 'ro-', color='#c44e52', label='Total Count')
ax2.set_ylabel('Total Donation Count', color='#c44e52')
ax.legend(loc='upper left')
ax2.legend(loc='upper right')

# 2. Active donors per year
ax = axes[0, 1]
active_per_year = [(df[f'COUNT{y}'] > 0).sum() for y in years]
ax.plot(years, active_per_year, 'bo-', markersize=10, linewidth=2)
ax.set_xlabel('Year')
ax.set_ylabel('Active Donors')
ax.set_title('Active Donors Per Year', fontweight='bold')
ax.grid(True, alpha=0.3)
for x, y in zip(years, active_per_year):
    ax.annotate(f'{y:,}', (x, y), textcoords="offset points", xytext=(0,10), ha='center')

# 3. Average donation per year
ax = axes[1, 0]
avg_per_year = [df[f'SUM{y}'].sum() / df[f'COUNT{y}'].sum() for y in years]
ax.plot(years, avg_per_year, 'go-', markersize=10, linewidth=2)
ax.set_xlabel('Year')
ax.set_ylabel('Average Donation (€)')
ax.set_title('Average Donation Amount Per Year', fontweight='bold')
ax.grid(True, alpha=0.3)
for x, y in zip(years, avg_per_year):
    ax.annotate(f'€{y:.2f}', (x, y), textcoords="offset points", xytext=(0,10), ha='center')

# 4. Retention: % of previous year donors who donated in current year
ax = axes[1, 1]
retention_rates = []
for i in range(1, len(years)):
    prev_year = years[i-1]
    curr_year = years[i]
    prev_donors = set(df[df[f'COUNT{prev_year}'] > 0]['Customer Number'])
    curr_donors = set(df[df[f'COUNT{curr_year}'] > 0]['Customer Number'])
    if len(prev_donors) > 0:
        retention = len(prev_donors & curr_donors) / len(prev_donors) * 100
    else:
        retention = 0
    retention_rates.append(retention)
    ax.bar(f'{prev_year}→{curr_year}', retention, color='#8172b3', alpha=0.7, edgecolor='black')
    ax.text(f'{prev_year}→{curr_year}', retention + 1, f'{retention:.1f}%', ha='center', fontweight='bold')

ax.set_ylabel('Retention Rate (%)')
ax.set_title('Year-over-Year Donor Retention', fontweight='bold')
ax.set_ylim(0, 100)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('temporal_analysis.png', dpi=150, bbox_inches='tight')
plt.close()

print("Temporal analysis visualizations saved to 'temporal_analysis.png'")

# ============================================================
# 8. GEOGRAPHIC ANALYSIS (Postcode regions)
# ============================================================
print("\n" + "="*60)
print("GEOGRAPHIC ANALYSIS")
print("="*60)

# Top regions by donor count and revenue
region_stats = df.groupby('Postcode_Region').agg(
    Donor_Count=('Customer Number', 'count'),
    Total_Revenue=('Monetary', 'sum'),
    Avg_Donation=('Monetary', 'mean'),
    Avg_Age=('Age', 'mean'),
    Pct_Female=('Gender', lambda x: (x=='female').mean()*100),
    Pct_Merch=('Merch_Buyer', 'mean')
).round(2)

region_stats = region_stats[region_stats['Donor_Count'] > 100].sort_values('Total_Revenue', ascending=False)

print("\nTop 15 Regions by Revenue:")
print(region_stats.head(15).to_string())

# Geographic visualization
fig, axes = plt.subplots(1, 2, figsize=(16, 7))

ax = axes[0]
top_regions = region_stats.head(15)
bars = ax.barh(range(len(top_regions)), top_regions['Total_Revenue'], color='#4c72b0', alpha=0.7, edgecolor='black')
ax.set_yticks(range(len(top_regions)))
ax.set_yticklabels(top_regions.index)
ax.set_xlabel('Total Revenue (€)')
ax.set_title('Top 15 Regions by Total Revenue', fontweight='bold')
ax.invert_yaxis()
for i, (idx, row) in enumerate(top_regions.iterrows()):
    ax.text(row['Total_Revenue'] + 10000, i, f"€{row['Total_Revenue']:,.0f}", va='center', fontsize=9)

ax = axes[1]
bars = ax.barh(range(len(top_regions)), top_regions['Donor_Count'], color='#55a868', alpha=0.7, edgecolor='black')
ax.set_yticks(range(len(top_regions)))
ax.set_yticklabels(top_regions.index)
ax.set_xlabel('Number of Donors')
ax.set_title('Top 15 Regions by Donor Count', fontweight='bold')
ax.invert_yaxis()
for i, (idx, row) in enumerate(top_regions.iterrows()):
    ax.text(row['Donor_Count'] + 100, i, f"{row['Donor_Count']:,}", va='center', fontsize=9)

plt.tight_layout()
plt.savefig('geographic_analysis.png', dpi=150, bbox_inches='tight')
plt.close()

print("Geographic analysis visualizations saved to 'geographic_analysis.png'")

# ============================================================
# 9. SAVE RESULTS
# ============================================================
print("\n" + "="*60)
print("SAVING RESULTS")
print("="*60)

# Save enriched dataset
output_cols = ['Customer Number', 'Gender', 'Date of Birth', 'Postcode', 'Postcode_Region',
               'Age', 'Recency', 'Frequency', 'Monetary', 'Avg_Donation', 'Active_Years',
               'Total_Merch', 'Merch_Buyer', 'Consistency_Score', 'Donation_Trend', 
               'Frequency_Trend', 'LTV_Proxy',
               'R_Score', 'F_Score', 'M_Score', 'RFM_Score', 'RFM_Group', 'RFM_Segment',
               'KMeans_Cluster'] + [f'COUNT{y}' for y in years] + [f'SUM{y}' for y in years]

df_output = df[output_cols].copy()
df_output.to_csv('customer_segmentation_results.csv', index=False, sep=';', decimal=',')
print("Enriched dataset saved to 'customer_segmentation_results.csv'")

# Save segment summaries
segment_stats.to_csv('rfm_segment_summary.csv', sep=';', decimal=',')
cluster_stats.to_csv('kmeans_segment_summary.csv', sep=';', decimal=',')
print("Segment summaries saved.")

# ============================================================
# 10. GENERATE RECOMMENDATIONS
# ============================================================
print("\n" + "="*60)
print("GENERATING RECOMMENDATIONS")
print("="*60)

recommendations = []

# RFM-based recommendations
champions = segment_stats.loc['Champions'] if 'Champions' in segment_stats.index else None
at_risk = segment_stats.loc['At Risk'] if 'At Risk' in segment_stats.index else None
lost = segment_stats.loc['Lost'] if 'Lost' in segment_stats.index else None
loyal = segment_stats.loc['Loyal Customers'] if 'Loyal Customers' in segment_stats.index else None
new_cust = segment_stats.loc['New Customers'] if 'New Customers' in segment_stats.index else None

if champions is not None:
    recommendations.append({
        'Segment': 'Champions (RFM)',
        'Priority': 'HIGH - Retain & Grow',
        'Count': int(champions['Count']),
        'Revenue_Share': f"{champions['Pct_of_Revenue']:.1f}%",
        'Action': 'Exclusive recognition program, early access to campaigns, personalized impact reports,'
                  ' upgrade requests (recurring donations), ambassador/referral program.'
    })

if loyal is not None:
    recommendations.append({
        'Segment': 'Loyal Customers (RFM)',
        'Priority': 'HIGH - Strengthen Loyalty',
        'Count': int(loyal['Count']),
        'Revenue_Share': f"{loyal['Pct_of_Revenue']:.1f}%",
        'Action': 'Regular impact updates, loyalty tiers with benefits, cross-sell merchandise,'
                  ' encourage recurring donation setup.'
    })

if at_risk is not None:
    recommendations.append({
        'Segment': 'At Risk (RFM)',
        'Priority': 'CRITICAL - Win Back',
        'Count': int(at_risk['Count']),
        'Revenue_Share': f"{at_risk['Pct_of_Revenue']:.1f}%",
        'Action': 'Urgent re-engagement campaign: "We miss you" emails, special matching gift offers,'
                  ' phone outreach for high-value, survey to understand lapse reasons.'
    })

if lost is not None:
    recommendations.append({
        'Segment': 'Lost (RFM)',
        'Priority': 'LOW - Reactivate Selectively',
        'Count': int(lost['Count']),
        'Revenue_Share': f"{lost['Pct_of_Revenue']:.1f}%",
        'Action': 'Low-cost digital reactivation (email/social), test win-back offers,'
                  ' focus only on those with historically high monetary value.'
    })

if new_cust is not None:
    recommendations.append({
        'Segment': 'New Customers (RFM)',
        'Priority': 'HIGH - Onboard & Convert',
        'Count': int(new_cust['Count']),
        'Revenue_Share': f"{new_cust['Pct_of_Revenue']:.1f}%",
        'Action': 'Welcome series (impact story, org transparency), second-donation incentive,'
                  ' merchandise offer, move to recurring giving.'
    })

# K-Means based recommendations
for idx, row in cluster_stats.iterrows():
    name = row['Segment_Name']
    if 'High-Value' in name or 'Loyalist' in name:
        recommendations.append({
            'Segment': f'{name} (K-Means)',
            'Priority': 'HIGH - Premium Stewardship',
            'Count': int(row['Count']),
            'Revenue_Share': f"{row['Pct_of_Revenue']:.1f}%",
            'Action': 'Major donor program, personalized stewardship, legacy giving discussions,'
                      ' exclusive events, impact investment opportunities.'
        })
    elif 'Regular' in name:
        recommendations.append({
            'Segment': f'{name} (K-Means)',
            'Priority': 'MEDIUM - Upgrade Path',
            'Count': int(row['Count']),
            'Revenue_Share': f"{row['Pct_of_Revenue']:.1f}%",
            'Action': 'Recurring donation conversion, increase gift amount asks,'
                      ' merchandise cross-sell, volunteer engagement.'
        })
    elif 'Growing' in name:
        recommendations.append({
            'Segment': f'{name} (K-Means)',
            'Priority': 'HIGH - Accelerate Growth',
            'Count': int(row['Count']),
            'Revenue_Share': f"{row['Pct_of_Revenue']:.1f}%",
            'Action': 'Momentum-based asks, matching gift campaigns,'
                      ' peer-to-peer fundraising tools, social proof messaging.'
        })
    elif 'Lapsed' in name or 'Inactive' in name:
        recommendations.append({
            'Segment': f'{name} (K-Means)',
            'Priority': 'MEDIUM - Targeted Reactivation',
            'Count': int(row['Count']),
            'Revenue_Share': f"{row['Pct_of_Revenue']:.1f}%",
            'Action': 'Segmented win-back: high past value → personal outreach;'
                      ' low past value → automated digital campaigns; test new cause areas.'
        })
    elif 'Occasional' in name or 'Low-Value' in name:
        recommendations.append({
            'Segment': f'{name} (K-Means)',
            'Priority': 'LOW - Cost-Efficient Engagement',
            'Count': int(row['Count']),
            'Revenue_Share': f"{row['Pct_of_Revenue']:.1f}%",
            'Action': 'Low-touch digital nurture, annual appeal only,'
                      ' social media engagement, convert to monthly micro-donations.'
        })

rec_df = pd.DataFrame(recommendations)
rec_df.to_csv('segment_recommendations.csv', index=False, sep=';')
print("Recommendations saved to 'segment_recommendations.csv'")

print("\n" + "="*60)
print("ANALYSIS COMPLETE")
print("="*60)
print("\nGenerated files:")
print("  - eda_overview.png")
print("  - rfm_segmentation.png")
print("  - kmeans_optimal_k.png")
print("  - kmeans_segmentation.png")
print("  - rfm_vs_kmeans_comparison.png")
print("  - temporal_analysis.png")
print("  - geographic_analysis.png")
print("  - customer_segmentation_results.csv (enriched dataset)")
print("  - rfm_segment_summary.csv")
print("  - kmeans_segment_summary.csv")
print("  - segment_recommendations.csv")
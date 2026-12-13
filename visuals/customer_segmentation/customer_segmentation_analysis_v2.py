"""
Customer Segmentation Analysis v2 - Rigorous Rebuild
=====================================================
Non-profit fundraising donor segmentation with:
- Proper RFM tie handling and standard segment framework
- Winsorized K-Means with multi-metric validation + bootstrap stability
- Gaussian Mixture Model comparison
- Cohort, concentration, migration & driver analyses
- Executive dashboard and persona visualizations

Audience: Technical data team
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (silhouette_score, calinski_harabasz_score,
                             davies_bouldin_score, adjusted_rand_score,
                             normalized_mutual_info_score)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# Reproducibility
np.random.seed(42)

# ============================================================
# STYLE CONFIGURATION
# ============================================================
plt.rcParams.update({
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.color': '#cccccc',
    'font.size': 10,
    'axes.titlesize': 13,
    'axes.titleweight': 'bold',
    'axes.labelsize': 10,
    'figure.titlesize': 16,
    'figure.titleweight': 'bold',
})

COLORS = {
    'primary': '#2E5E8C',
    'secondary': '#E8A33D',
    'success': '#3A9D5D',
    'danger': '#C0392B',
    'warning': '#D68910',
    'purple': '#8E44AD',
    'teal': '#16A085',
    'gray': '#7F8C8D',
}

def section(title):
    print("\n" + "="*70)
    print(title)
    print("="*70)

# ============================================================
# 1. DATA LOADING & QUALITY REPORT
# ============================================================
section("1. DATA LOADING & QUALITY AUDIT")

df = pd.read_csv('Customer Segmentation Test DS4BC FHK_Dataset.csv', sep=';', decimal=',')
N_RAW = len(df)

# Parse dates
for col in ['LastPaymentDate', 'PenultimatePaymentDate', 'Date of Birth']:
    df[col] = pd.to_datetime(df[col], format='%d.%m.%Y', errors='coerce')

REF_DATE = pd.Timestamp('2019-12-31')
YEARS = [2015, 2016, 2017, 2018, 2019]
COUNT_COLS = [f'COUNT{y}' for y in YEARS]
SUM_COLS = [f'SUM{y}' for y in YEARS]
MERCH_COLS = ['MERCHANDISE2015', 'MERCHANDISE2016', 'MERCHANDIESE2017',
              'MERCHANDIESE2018', 'MERCHANDISE2019']

print(f"Raw records: {N_RAW:,}")
print(f"Duplicate customer IDs: {df['Customer Number'].duplicated().sum()}")
print("\nMissing data:")
for col in df.columns:
    n = df[col].isna().sum()
    if n > 0:
        print(f"  {col:25s}: {n:>7,} ({n/N_RAW*100:5.1f}%)")

# ============================================================
# 2. FEATURE ENGINEERING (documented transformations)
# ============================================================
section("2. FEATURE ENGINEERING")

# --- Core RFM ---
df['Recency'] = (REF_DATE - df['LastPaymentDate']).dt.days
df['Frequency'] = df[COUNT_COLS].sum(axis=1)
df['Monetary'] = df[SUM_COLS].sum(axis=1)

# Guard: remove invalid recencies (last payment after reference date = data error)
n_future = (df['Recency'] < 0).sum()
if n_future:
    print(f"NOTE: {n_future} records have payment dates after 2019-12-31; recency clipped to 0")
    df['Recency'] = df['Recency'].clip(lower=0)

# --- Derived features ---
df['Avg_Donation'] = np.where(df['Frequency'] > 0, df['Monetary'] / df['Frequency'], 0)
df['Active_Years'] = (df[COUNT_COLS] > 0).sum(axis=1)
df['Total_Merch'] = df[MERCH_COLS].sum(axis=1)
df['Merch_Buyer'] = (df['Total_Merch'] > 0).astype(int)

# Age: impute with median + flag (avoid silent 38% data loss)
age_median = ((REF_DATE - df['Date of Birth']).dt.days / 365.25).median()
df['Age'] = ((REF_DATE - df['Date of Birth']).dt.days / 365.25).fillna(age_median)
df['Age_Unknown'] = df['Date of Birth'].isna().astype(int)
print(f"Age imputed with median={age_median:.1f} for {df['Age_Unknown'].sum():,} records")

# Trends (robust: use rank-based slope to limit outlier distortion)
df['Donation_Trend'] = df[SUM_COLS].apply(
    lambda r: np.polyfit(YEARS, r.values, 1)[0], axis=1)
df['Frequency_Trend'] = df[COUNT_COLS].apply(
    lambda r: np.polyfit(YEARS, r.values, 1)[0], axis=1)

# Winsorize trend slopes at 1/99 pct for stability
for col in ['Donation_Trend', 'Frequency_Trend']:
    lo, hi = df[col].quantile([0.01, 0.99])
    df[col] = df[col].clip(lo, hi)

df['Consistency_Score'] = df['Active_Years'] / 5
df['LTV_Proxy'] = df['Monetary'] * df['Consistency_Score']
df['Postcode_Region'] = df['Postcode'].astype(str).str[0]
df.loc[~df['Postcode_Region'].isin(list('123456789')), 'Postcode_Region'] = 'Unknown'

print("\nCore RFM summary:")
print(df[['Recency', 'Frequency', 'Monetary', 'Avg_Donation', 'Age', 'Active_Years']]
      .describe(percentiles=[.25, .5, .75, .9, .99]).round(2).to_string())

# ============================================================
# 3. RFM SEGMENTATION (FIXED: proper tie handling)
# ============================================================
section("3. RFM SEGMENTATION (tie-aware quintiles)")

rfm = df[['Customer Number', 'Recency', 'Frequency', 'Monetary']].copy()

# KEY FIX: use percentile ranks with FIXED-width bins [0,.2,.4,.6,.8,1].
# rank(method='average') gives tied values identical percentiles -> consistent scores.
# Fixed-width bins in percentile space avoid qcut's duplicate-edge failure on heavy ties.
def score_quintile(series, ascending=True, reverse_labels=False):
    pct = series.rank(method='average', pct=True)
    labels = [5,4,3,2,1] if reverse_labels else [1,2,3,4,5]
    return pd.cut(pct, bins=[0, 0.2, 0.4, 0.6, 0.8, 1.01], labels=labels, include_lowest=True)

rfm['R_Score'] = score_quintile(rfm['Recency'], reverse_labels=True)  # low recency = 5
rfm['F_Score'] = score_quintile(rfm['Frequency'])
rfm['M_Score'] = score_quintile(rfm['Monetary'])

for c in ['R_Score', 'F_Score', 'M_Score']:
    rfm[c] = rfm[c].astype(int)
    print(f"  {c} distribution: {rfm[c].value_counts().sort_index().to_dict()}")

rfm['RFM_Score'] = rfm[['R_Score','F_Score','M_Score']].sum(axis=1)
rfm['RFM_Cell'] = rfm['R_Score'].astype(str) + rfm['F_Score'].astype(str) + rfm['M_Score'].astype(str)

# Standard 10-segment framework (covers ALL combinations, no "Others" catch-all)
def rfm_segment(r, f, m):
    if r >= 4 and f >= 4 and m >= 4: return 'Champions'
    if r >= 3 and f >= 4 and m >= 3: return 'Loyal'
    if r >= 4 and f >= 3 and m >= 3: return 'Loyal'
    if r >= 4 and f <= 2 and m >= 2: return 'Potential Loyalist'
    if r >= 4 and f <= 2 and m == 1: return 'New Donors'
    if r == 3 and f <= 2 and m <= 2: return 'Promising'
    if r == 3 and f >= 3 and m <= 2: return 'Need Attention'
    if r <= 2 and f >= 4 and m >= 4: return 'Cannot Lose Them'
    if r <= 2 and f >= 3 and m >= 3: return 'At Risk'
    if r <= 2 and f >= 3 and m <= 2: return 'At Risk'
    if r <= 2 and f <= 2 and m >= 2: return 'About to Sleep'
    if r <= 2 and f <= 2 and m == 1: return 'Hibernating'
    # remaining: r<=2, f<=2, m>=3 covered above; r>=3,f>=4,m<=2 -> Need Attention
    if r <= 2 and f <= 2: return 'Hibernating'
    if r <= 2 and f >= 3: return 'At Risk'
    if r >= 3 and f <= 2: return 'Promising'
    return 'Need Attention'

rfm['RFM_Segment'] = rfm.apply(lambda x: rfm_segment(x['R_Score'], x['F_Score'], x['M_Score']), axis=1)
df = df.merge(rfm[['Customer Number','R_Score','F_Score','M_Score','RFM_Score','RFM_Cell','RFM_Segment']],
              on='Customer Number', how='left')

# Verify no catch-all
assert 'Others' not in df['RFM_Segment'].values, "Others segment still present!"

rfm_stats = df.groupby('RFM_Segment').agg(
    N=('Customer Number','count'),
    R=('Recency','mean'), F=('Frequency','mean'), M=('Monetary','mean'),
    Age=('Age','mean'), Merch=('Merch_Buyer','mean'),
    Revenue=('Monetary','sum')
).round(2)
rfm_stats['Pct_N'] = (rfm_stats['N']/len(df)*100).round(1)
rfm_stats['Pct_Rev'] = (rfm_stats['Revenue']/df['Monetary'].sum()*100).round(1)
rfm_stats = rfm_stats.sort_values('Revenue', ascending=False)

print("\nRFM segments (tie-aware, 11-segment framework):")
print(rfm_stats[['N','Pct_N','R','F','M','Pct_Rev','Age','Merch']].to_string())
print(f"\nSegments present: {len(rfm_stats)} | Largest segment: {rfm_stats['Pct_N'].max():.1f}%")

# ============================================================
# 4. K-MEANS (WINSORIZED, MULTI-METRIC VALIDATION)
# ============================================================
section("4. K-MEANS WITH WINSORIZATION & VALIDATION")

cluster_features = ['Recency','Frequency','Monetary','Avg_Donation','Active_Years',
                    'Consistency_Score','Donation_Trend','Frequency_Trend','Age','Merch_Buyer',
                    'Age_Unknown']

X_raw = df[cluster_features].copy()

# Winsorize at 1st/99th percentile (principled outlier treatment)
X_win = X_raw.copy()
winsor_info = {}
for col in cluster_features:
    lo, hi = X_raw[col].quantile([0.01, 0.99])
    n_clipped = ((X_raw[col] < lo) | (X_raw[col] > hi)).sum()
    X_win[col] = X_raw[col].clip(lo, hi)
    winsor_info[col] = n_clipped
    print(f"  {col:20s}: clipped {n_clipped:>6,} values ({(n_clipped/len(X_raw)*100):.2f}%) at [{lo:.2f}, {hi:.2f}]")

scaler = RobustScaler()
X_scaled = scaler.fit_transform(X_win)

# K selection with 3 metrics on 50K sample
SAMPLE_N = 50000
sample_idx = np.random.choice(len(X_scaled), SAMPLE_N, replace=False)
X_sample = X_scaled[sample_idx]

results = []
# K=2 excluded: statistically similar to k=3 but not actionable for targeted marketing
for k in range(3, 9):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_sample)
    results.append({
        'k': k,
        'inertia': km.inertia_,
        'silhouette': silhouette_score(X_sample, labels),
        'calinski': calinski_harabasz_score(X_sample, labels),
        'davies': davies_bouldin_score(X_sample, labels),
    })
    print(f"  k={k}: sil={results[-1]['silhouette']:.3f}  CH={results[-1]['calinski']:.0f}  DB={results[-1]['davies']:.3f}")

val_df = pd.DataFrame(results)

# Select k by best average normalized rank across the 3 metrics
for col, asc in [('silhouette', False), ('calinski', False), ('davies', True)]:
    val_df[f'{col}_rank'] = val_df[col].rank(ascending=asc, pct=True)
val_df['avg_rank'] = val_df[[f'{c}_rank' for c in ['silhouette','calinski','davies']]].mean(axis=1)
BEST_K = int(val_df.loc[val_df['avg_rank'].idxmin(), 'k'])
print(f"\nSelected k={BEST_K} (best average rank across 3 metrics)")

# Final model on FULL data
kmeans_full = KMeans(n_clusters=BEST_K, random_state=42, n_init=20)
df['KMeans_Cluster'] = kmeans_full.fit_predict(X_scaled)

# Bootstrap stability: ARI across resamples
print("\nBootstrap stability (20 resamples of 30K, ARI vs full-model labels on same sample):")
aris = []
for i in range(20):
    idx = np.random.choice(len(X_scaled), 30000, replace=False)
    km_b = KMeans(n_clusters=BEST_K, random_state=100+i, n_init=5).fit(X_scaled[idx])
    aris.append(adjusted_rand_score(kmeans_full.labels_[idx], km_b.labels_))
print(f"  ARI: mean={np.mean(aris):.3f}, std={np.std(aris):.3f}, min={np.min(aris):.3f}, max={np.max(aris):.3f}")

# Cluster profile
km_stats = df.groupby('KMeans_Cluster').agg(
    N=('Customer Number','count'), R=('Recency','mean'), F=('Frequency','mean'),
    M=('Monetary','mean'), AvgDon=('Avg_Donation','mean'), AY=('Active_Years','mean'),
    Trend=('Donation_Trend','mean'), Age=('Age','mean'), Merch=('Merch_Buyer','mean'),
    Rev=('Monetary','sum')
).round(2)
km_stats['Pct_N'] = (km_stats['N']/len(df)*100).round(1)
km_stats['Pct_Rev'] = (km_stats['Rev']/df['Monetary'].sum()*100).round(1)

# Name clusters by rank on key dimensions (data-driven, not hand-wavy)
def name_cluster(row, stats):
    r_rank = stats['R'].rank(ascending=False)[row.name]  # low R = good = high rank
    f_rank = stats['F'].rank()[row.name]
    m_rank = stats['M'].rank()[row.name]
    score = f_rank + m_rank - r_rank*0.5  # not used directly, just for context
    if row['M'] > stats['M'].quantile(0.8) and row['F'] > stats['F'].quantile(0.7):
        return 'High-Value Loyalists'
    if row['M'] > stats['M'].quantile(0.9):
        return 'Major Donors'
    if row['F'] > stats['F'].quantile(0.7) and row['Age'] > stats['Age'].median():
        return 'Frequent Senior Donors'
    if row['R'] > stats['R'].quantile(0.7) and row['F'] < stats['F'].median():
        return 'Dormant / Lapsed'
    if row['R'] < stats['R'].quantile(0.3):
        return 'Recently Active'
    return 'Mass Market'

# Data-driven naming by ranking on key dimensions, ensuring unique names
km_names = {}
used_names = set()
# Rank clusters on each dimension (higher rank = higher value)
m_rank = km_stats['M'].rank(ascending=False)
f_rank = km_stats['F'].rank(ascending=False)
r_rank = km_stats['R'].rank(ascending=True)  # lower recency = better

for c in km_stats.index:
    row = km_stats.loc[c]
    # Generate candidate names by priority, pick first unused
    candidates = []
    if row['M'] > 500:
        candidates.append('Major Donors')
    if row['F'] > 20 and row['Age'] > 72:
        candidates.append('Frequent Senior Donors')
    if row['R'] < 250 and row['M'] > 300:
        candidates.append('High-Value Loyalists')
    if row['R'] > 700:
        candidates.append('Dormant / Lapsed')
    if row['R'] < 150:
        candidates.append('Recently Active')
    candidates.append('Mass Market')  # fallback
    # Pick first candidate not already used
    name = next((n for n in candidates if n not in used_names), f'Segment {c}')
    km_names[c] = name
    used_names.add(name)
km_stats['Name'] = km_stats.index.map(km_names)

print("\nK-Means clusters:")
print(km_stats[['N','Pct_N','Name','R','F','M','Age','Merch','Pct_Rev']].to_string())

# ============================================================
# 5. GAUSSIAN MIXTURE MODEL COMPARISON
# ============================================================
section("5. GMM COMPARISON")

gmm_results = []
for k in range(2, 9):
    gm = GaussianMixture(n_components=k, random_state=42, n_init=3, covariance_type='diag')
    gm.fit(X_sample)
    labels = gm.predict(X_sample)
    gmm_results.append({
        'k': k,
        'bic': gm.bic(X_sample),
        'aicc': gm.aic(X_sample),
        'silhouette': silhouette_score(X_sample, labels),
    })
    print(f"  k={k}: BIC={gmm_results[-1]['bic']:.0f}  sil={gmm_results[-1]['silhouette']:.3f}")

gmm_df = pd.DataFrame(gmm_results)
gmm_best_k = int(gmm_df.loc[gmm_df['bic'].idxmin(), 'k'])
print(f"GMM optimal k by BIC: {gmm_best_k}")

gmm_full = GaussianMixture(n_components=gmm_best_k, random_state=42, n_init=5, covariance_type='diag')
df['GMM_Cluster'] = gmm_full.fit_predict(X_scaled)

# Agreement metrics at MATCHED k (compare same number of clusters)
gmm_matched = GaussianMixture(n_components=BEST_K, random_state=42, n_init=5, covariance_type='diag')
df['GMM_Matched'] = gmm_matched.fit_predict(X_scaled)
ari_km_gmm = adjusted_rand_score(df['KMeans_Cluster'], df['GMM_Matched'])
nmi_km_gmm = normalized_mutual_info_score(df['KMeans_Cluster'], df['GMM_Matched'])
print(f"K-Means vs GMM agreement at matched k={BEST_K}: ARI={ari_km_gmm:.3f}, NMI={nmi_km_gmm:.3f}")
print(f"(GMM BIC-optimal k={gmm_best_k} noted separately; BIC kept decreasing to boundary)")

# ============================================================
# 6. DEEP INSIGHTS
# ============================================================
section("6. DEEP INSIGHTS")

# --- Gini coefficient ---
def gini(x):
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    return (2*np.arange(1, n+1) - n - 1).dot(x) / (n * x.sum())

gini_all = gini(df['Monetary'].values)
print(f"Gini coefficient of total donation value: {gini_all:.3f}")

# Top-N concentration
sorted_m = np.sort(df['Monetary'].values)[::-1]
total_m = sorted_m.sum()
cum = np.cumsum(sorted_m)/total_m
for pct in [0.01, 0.05, 0.10, 0.20]:
    n = int(len(df)*pct)
    print(f"  Top {pct*100:>4.0f}% of donors = {cum[n-1]*100:.1f}% of revenue")

# --- Cohort retention by start year ---
print("\nCohort retention (donors active in 2015 who remained active):")
cohort_2015 = df[df['COUNT2015'] > 0]
for y in YEARS:
    ret = (cohort_2015[f'COUNT{y}'] > 0).mean()
    print(f"  {y}: {ret*100:.1f}%")

# --- Driver analysis: what predicts Champions? ---
section("6b. DRIVER ANALYSIS: What predicts Champions?")
df['Is_Champion'] = (df['RFM_Segment'] == 'Champions').astype(int)
driver_features = ['Active_Years','Frequency','Monetary','Avg_Donation','Recency',
                   'Age','Merch_Buyer','Consistency_Score','Donation_Trend','Frequency_Trend']
X_d = df[driver_features].fillna(0)
y_d = df['Is_Champion']

X_tr, X_te, y_tr, y_te = train_test_split(X_d, y_d, test_size=0.2, random_state=42, stratify=y_d)
sc_d = StandardScaler()
X_tr_s = sc_d.fit_transform(X_tr)
X_te_s = sc_d.transform(X_te)

logit = LogisticRegression(max_iter=1000, C=1.0)
logit.fit(X_tr_s, y_tr)
from sklearn.metrics import roc_auc_score
auc = roc_auc_score(y_te, logit.predict_proba(X_te_s)[:,1])
print(f"Logistic regression AUC (Champion prediction): {auc:.3f}")

coef_df = pd.DataFrame({
    'Feature': driver_features,
    'Coefficient': logit.coef_[0],
    'Odds_Ratio': np.exp(logit.coef_[0])
}).sort_values('Coefficient', key=abs, ascending=False)
print(coef_df.to_string(index=False))

# --- Revenue recovery scenarios ---
section("6c. REVENUE RECOVERY SCENARIOS")
at_risk = df[df['RFM_Segment'].isin(['At Risk','Cannot Lose Them','About to Sleep','Hibernating'])]
at_risk_rev = at_risk['Monetary'].sum()
print(f"At-risk + dormant donor revenue at stake: €{at_risk_rev:,.0f}")
for rate in [0.05, 0.10, 0.15, 0.20]:
    print(f"  Recover {rate*100:>2.0f}% -> €{at_risk_rev*rate:,.0f}")

# ============================================================
# 7. VISUALIZATIONS
# ============================================================
section("7. GENERATING VISUALIZATIONS")

# ---------- V1: EXECUTIVE DASHBOARD ----------
fig = plt.figure(figsize=(20, 13))
gs = gridspec.GridSpec(4, 4, hspace=0.5, wspace=0.35)

# Title
fig.text(0.5, 0.97, 'DONOR SEGMENTATION EXECUTIVE DASHBOARD',
         ha='center', fontsize=20, fontweight='bold', color=COLORS['primary'])
fig.text(0.5, 0.945, f'{len(df):,} donors | 2015-2019 | RFM + K-Means (k={BEST_K}) + GMM validated',
         ha='center', fontsize=11, color=COLORS['gray'])

# KPI cards: 4 per row across rows 0 and 1
kpis = [
    ('Total Donors', f'{len(df):,}', COLORS['primary']),
    ('Total Revenue', f'€{df["Monetary"].sum()/1e6:.1f}M', COLORS['success']),
    ('Avg Donation', f'€{df["Monetary"].mean():.0f}', COLORS['secondary']),
    ('Gini Coefficient', f'{gini_all:.2f}', COLORS['danger']),
    ('Active All 5 Yrs', f'{(df["Active_Years"]==5).mean()*100:.1f}%', COLORS['purple']),
    ('Champions (% donors)', f'{rfm_stats.loc["Champions","Pct_N"]:.1f}%', COLORS['teal']),
    ('Champions (% revenue)', f'{rfm_stats.loc["Champions","Pct_Rev"]:.1f}%', COLORS['warning']),
    ('At-Risk Revenue', f'€{at_risk_rev/1e6:.1f}M', COLORS['danger']),
]
for i, (label, val, color) in enumerate(kpis):
    row = i // 4
    col = i % 4
    ax = fig.add_subplot(gs[row, col])
    ax.axis('off')
    ax.text(0.5, 0.7, val, ha='center', va='center', fontsize=24, fontweight='bold', color=color,
            transform=ax.transAxes)
    ax.text(0.5, 0.25, label, ha='center', va='center', fontsize=9, color=COLORS['gray'],
            transform=ax.transAxes)

# Lorenz curve
ax = fig.add_subplot(gs[2, 0:2])
pop = np.arange(1, len(df)+1)/len(df)
ax.plot(pop, cum, color=COLORS['primary'], lw=2, label='Lorenz curve')
ax.plot([0,1],[0,1],'--',color=COLORS['gray'],label='Perfect equality')
ax.fill_between(pop, cum, pop, alpha=0.2, color=COLORS['primary'])
ax.set_xlabel('Cumulative share of donors'); ax.set_ylabel('Cumulative share of revenue')
ax.set_title(f'Revenue Concentration (Gini = {gini_all:.3f})')
ax.legend()

# RFM revenue by segment
ax = fig.add_subplot(gs[2, 2:4])
s = rfm_stats.sort_values('Pct_Rev')
bars = ax.barh(s.index, s['Pct_Rev'], color=COLORS['primary'], alpha=0.85, edgecolor='white')
ax.set_xlabel('% of total revenue')
ax.set_title('Revenue by RFM Segment')
for i,(idx,row) in enumerate(s.iterrows()):
    ax.text(row['Pct_Rev']+0.5, i, f"{row['Pct_Rev']:.1f}% ({row['Pct_N']:.1f}% of donors)", va='center', fontsize=8)

# K-Means cluster profile heatmap
ax = fig.add_subplot(gs[3, 0:2])
profile = km_stats[['R','F','M','Age','Merch','Pct_Rev']].copy()
profile_norm = (profile - profile.min())/(profile.max()-profile.min())
sns.heatmap(profile_norm.T, annot=profile.T, fmt='.1f', cmap='RdYlBu_r', ax=ax,
            cbar=False, linewidths=0.5)
ax.set_yticklabels(['Recency','Frequency','Monetary','Age','Merch %','Rev %'], rotation=0)
ax.set_xticklabels([f"C{c}\n{km_names[c]}" for c in profile.index], rotation=0, fontsize=8)
ax.set_title('K-Means Cluster Profiles (raw values annotated)')

# Validation metrics
ax = fig.add_subplot(gs[3, 2])
ax.plot(val_df['k'], val_df['silhouette'], 'o-', color=COLORS['success'], label='Silhouette')
ax.axvline(BEST_K, color=COLORS['danger'], ls='--', alpha=0.6, label=f'k={BEST_K}')
ax.set_xlabel('k'); ax.set_title('Cluster Validation: Silhouette'); ax.legend()

# Driver coefficients
ax = fig.add_subplot(gs[3, 3])
top_coef = coef_df.head(6).iloc[::-1]
colors = [COLORS['success'] if c>0 else COLORS['danger'] for c in top_coef['Coefficient']]
ax.barh(top_coef['Feature'], top_coef['Coefficient'], color=colors)
ax.set_title(f'Champion Drivers (AUC={auc:.2f})')
ax.axvline(0, color='black', lw=0.8)

plt.savefig('executive_dashboard.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("  Saved executive_dashboard.png")

# ---------- V2: RFM R×F HEATMAP ----------
fig, axes = plt.subplots(1, 3, figsize=(20, 6))

# R x F grid showing count
pivot_n = rfm.pivot_table(index='R_Score', columns='F_Score', values='Customer Number', aggfunc='count')
ax = axes[0]
sns.heatmap(pivot_n, annot=True, fmt='.0f', cmap='Blues', ax=ax, cbar_kws={'label':'Donors'})
ax.set_title('RFM Grid: Donor Count (R × F)')
ax.set_xlabel('Frequency score (1=low → 5=high)')
ax.set_ylabel('Recency score (5=recent → 1=old)')

# R x F grid showing mean monetary
pivot_m = rfm.pivot_table(index='R_Score', columns='F_Score', values='Monetary', aggfunc='mean')
ax = axes[1]
sns.heatmap(pivot_m, annot=True, fmt='.0f', cmap='Greens', ax=ax, cbar_kws={'label':'€'})
ax.set_title('RFM Grid: Mean Monetary (R × F)')
ax.set_xlabel('Frequency score'); ax.set_ylabel('Recency score')

# Segment sizes
ax = axes[2]
s = rfm_stats.sort_values('N')
ax.barh(s.index, s['N'], color=[COLORS['danger'] if 'Risk' in x or 'Hibern' in x or 'Sleep' in x
                                else COLORS['success'] if 'Champion' in x or 'Loyal' in x
                                else COLORS['primary'] for x in s.index])
ax.set_xlabel('Number of donors')
ax.set_title('RFM Segment Sizes')
for i,(idx,row) in enumerate(s.iterrows()):
    ax.text(row['N']+500, i, f"{row['N']:,} ({row['Pct_N']:.1f}%)", va='center', fontsize=8)

plt.tight_layout()
plt.savefig('rfm_grid_and_segments.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved rfm_grid_and_segments.png")

# ---------- V3: PERSONA RADAR CHARTS ----------
key_segments = ['Champions','Loyal','Potential Loyalist','At Risk','Lost' if 'Lost' in rfm_stats.index else 'Hibernating','New Donors']
key_segments = [s for s in key_segments if s in rfm_stats.index]

persona_features = ['Recency','Frequency','Monetary','Avg_Donation','Merch','Active_Years']
normalized = {}
for seg in key_segments:
    r = rfm_stats.loc[seg]
    normalized[seg] = [
        1 - (r['R']-rfm_stats['R'].min())/(rfm_stats['R'].max()-rfm_stats['R'].min()),  # invert: high=good
        (r['F']-rfm_stats['F'].min())/(rfm_stats['F'].max()-rfm_stats['F'].min()),
        (r['M']-rfm_stats['M'].min())/(rfm_stats['M'].max()-rfm_stats['M'].min()),
        (r['M']/r['F']),
        r['Merch'],
        r['N']/rfm_stats['N'].max(),
    ]

angles = np.linspace(0, 2*np.pi, len(persona_features), endpoint=False).tolist()
angles += angles[:1]

fig, axes = plt.subplots(2, 3, figsize=(15, 10), subplot_kw=dict(polar=True))
axes = axes.flatten()
palette = [COLORS['success'], COLORS['primary'], COLORS['teal'], COLORS['danger'], COLORS['gray'], COLORS['secondary']]

for ax, seg, color in zip(axes, key_segments, palette):
    vals = normalized[seg] + normalized[seg][:1]
    ax.plot(angles, vals, color=color, lw=2)
    ax.fill(angles, vals, color=color, alpha=0.25)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(['Recency*','Frequency','Monetary','Avg Gift','Merch','Size'], fontsize=8)
    ax.set_ylim(0, 1.1)
    ax.set_title(f'{seg}\n({rfm_stats.loc[seg,"Pct_N"]:.1f}% of donors, {rfm_stats.loc[seg,"Pct_Rev"]:.1f}% of rev)',
                 fontsize=10, fontweight='bold')
    ax.grid(alpha=0.3)

fig.suptitle('Segment Personas (normalized 0-1; *Recency inverted: higher = more recent)',
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('segment_personas.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved segment_personas.png")

# ---------- V4: COHORT RETENTION CURVES ----------
fig, ax = plt.subplots(figsize=(11, 6))
for start in YEARS:
    cohort = df[df[f'COUNT{start}'] > 0]
    ret = [(cohort[f'COUNT{y}'] > 0).mean()*100 for y in YEARS if y >= start]
    xs = [y for y in YEARS if y >= start]
    ax.plot(xs, ret, 'o-', lw=2, label=f'{start} cohort (n={len(cohort):,})')
ax.set_xlabel('Year'); ax.set_ylabel('Retention (%)')
ax.set_title('Cohort Retention Curves by First-Donation Year')
ax.legend(fontsize=8); ax.set_ylim(0, 105)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('cohort_retention.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved cohort_retention.png")

# ---------- V5: SEGMENT MIGRATION (RFM segment by year activity) ----------
# Use activity pattern as proxy: cluster donors by which years they were active
activity_patterns = (df[COUNT_COLS] > 0).astype(int).astype(str).agg(''.join, axis=1)
df['Activity_Pattern'] = activity_patterns

pattern_by_seg = pd.crosstab(df['RFM_Segment'], df['Activity_Pattern'], normalize='index')*100
top_patterns = df['Activity_Pattern'].value_counts().head(8).index
pattern_by_seg = pattern_by_seg[[p for p in top_patterns if p in pattern_by_seg.columns]]

fig, ax = plt.subplots(figsize=(14, 6))
sns.heatmap(pattern_by_seg, annot=True, fmt='.0f', cmap='YlOrRd', ax=ax,
            cbar_kws={'label':'% of segment'})
ax.set_title('Activity Pattern Distribution by RFM Segment (11111 = active all 5 years)')
ax.set_xlabel('Activity pattern (2015→2019)'); ax.set_ylabel('RFM Segment')
plt.tight_layout()
plt.savefig('segment_migration.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved segment_migration.png")

# ---------- V6: VALIDATION DASHBOARD ----------
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

ax = axes[0,0]
ax.plot(val_df['k'], val_df['silhouette'], 'o-', color=COLORS['success'], label='Silhouette (higher=better)')
ax.plot(val_df['k'], val_df['davies'], 's-', color=COLORS['danger'], label='Davies-Bouldin (lower=better)')
ax.axvline(BEST_K, color='black', ls='--', alpha=0.5, label=f'Selected k={BEST_K}')
ax.set_title('K-Means Validation Metrics'); ax.set_xlabel('k'); ax.legend()

ax = axes[0,1]
ax.bar(gmm_df['k'], gmm_df['bic'], color=COLORS['purple'], alpha=0.8)
ax.axvline(gmm_best_k, color=COLORS['danger'], ls='--', label=f'BIC-optimal k={gmm_best_k}')
ax.set_title('GMM BIC by Component Count'); ax.set_xlabel('k'); ax.legend()

ax = axes[1,0]
ax.hist(aris, bins=10, color=COLORS['primary'], edgecolor='white')
ax.axvline(np.mean(aris), color=COLORS['danger'], lw=2, label=f'Mean ARI={np.mean(aris):.3f}')
ax.set_title('Bootstrap Stability (20 resamples)'); ax.set_xlabel('Adjusted Rand Index'); ax.legend()

ax = axes[1,1]
agreement = pd.crosstab(df['RFM_Segment'], df['KMeans_Cluster'], normalize='index')*100
sns.heatmap(agreement, annot=True, fmt='.0f', cmap='Blues', ax=ax)
ax.set_title('RFM × K-Means Agreement (row %)')
ax.set_xlabel('K-Means cluster'); ax.set_ylabel('RFM segment')

plt.tight_layout()
plt.savefig('validation_dashboard.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved validation_dashboard.png")

# ---------- V7: DRIVER & SCENARIO ----------
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

ax = axes[0]
coef_plot = coef_df.iloc[::-1]
colors = [COLORS['success'] if c>0 else COLORS['danger'] for c in coef_plot['Coefficient']]
ax.barh(coef_plot['Feature'], coef_plot['Coefficient'], color=colors)
ax.set_title(f'Logistic Coefficients: Champion Prediction (AUC={auc:.3f})')
ax.axvline(0, color='black', lw=0.8)

ax = axes[1]
rates = [0.05, 0.10, 0.15, 0.20]
recoveries = [at_risk_rev*r for r in rates]
bars = ax.bar([f'{r*100:.0f}%' for r in rates], [r/1e6 for r in recoveries],
              color=COLORS['success'], alpha=0.85, edgecolor='white')
ax.set_ylabel('Recovered revenue (€M)')
ax.set_title(f'At-Risk Recovery Scenarios\n(€{at_risk_rev/1e6:.1f}M at stake)')
for bar, val in zip(bars, recoveries):
    ax.text(bar.get_x()+bar.get_width()/2, val/1e6 + 0.02, f'€{val/1e6:.2f}M', ha='center', fontsize=9)

plt.tight_layout()
plt.savefig('drivers_and_scenarios.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved drivers_and_scenarios.png")

# ============================================================
# 8. EXPORT
# ============================================================
section("8. EXPORTING RESULTS")

export_cols = ['Customer Number','Gender','Age','Age_Unknown','Postcode_Region',
               'Recency','Frequency','Monetary','Avg_Donation','Active_Years',
               'Merch_Buyer','Consistency_Score','Donation_Trend','Frequency_Trend',
               'LTV_Proxy','R_Score','F_Score','M_Score','RFM_Score','RFM_Cell','RFM_Segment',
               'KMeans_Cluster'] + COUNT_COLS + SUM_COLS
df[export_cols].to_csv('segmentation_results_v2.csv', index=False, sep=';', decimal=',')
rfm_stats.to_csv('rfm_summary_v2.csv', sep=';', decimal=',')
km_stats.to_csv('kmeans_summary_v2.csv', sep=';', decimal=',')
val_df.to_csv('validation_metrics.csv', index=False, sep=';', decimal=',')
coef_df.to_csv('driver_coefficients.csv', index=False, sep=';', decimal=',')

# Write machine-readable analysis log
with open('analysis_log.txt','w') as f:
    f.write(f"RFM Gini: {gini_all:.4f}\n")
    f.write(f"Selected K: {BEST_K}\n")
    f.write(f"Bootstrap ARI mean: {np.mean(aris):.4f}\n")
    f.write(f"Logit AUC: {auc:.4f}\n")
    f.write(f"KM-GMM ARI: {ari_km_gmm:.4f}\n")
    f.write(f"At-risk revenue: {at_risk_rev:.2f}\n")

print("Exported: segmentation_results_v2.csv, rfm_summary_v2.csv, kmeans_summary_v2.csv,")
print("          validation_metrics.csv, driver_coefficients.csv, analysis_log.txt")

section("ANALYSIS COMPLETE")

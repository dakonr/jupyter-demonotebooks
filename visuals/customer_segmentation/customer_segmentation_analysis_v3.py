"""
Customer Segmentation Analysis v3 - Insight & Outreach Focus
============================================================
Non-profit fundraising (DS4BC FHK). Answers:
1) Why is revenue shrinking/volatile 2015-2019?
2) Where is the donor base leaking?
3) Which hidden high-potential donors should we contact first?

Methods (required): RFM (tie-aware) + K-Means (winsorized, validated)
Plus: action-oriented opportunity scoring for outreach prioritization.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.preprocessing import RobustScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score, adjusted_rand_score
import warnings
warnings.filterwarnings('ignore')
np.random.seed(42)

plt.rcParams.update({
    'figure.facecolor': 'white', 'axes.facecolor': 'white', 'axes.grid': True,
    'grid.alpha': 0.25, 'grid.color': '#cccccc', 'font.size': 10,
    'axes.titlesize': 12, 'axes.titleweight': 'bold', 'axes.labelsize': 10,
    'figure.titlesize': 15, 'figure.titleweight': 'bold',
})
C = {'blue':'#2E5E8C','orange':'#E8A33D','green':'#3A9D5D','red':'#C0392B',
     'purple':'#8E44AD','teal':'#16A085','gray':'#7F8C8D','dark':'#2C3E50','light':'#BDC3C7'}

def sec(t):
    print('\n' + '='*70 + '\n' + t + '\n' + '='*70)

# ------------------------------------------------------------
# 1. LOAD & CLEAN
# ------------------------------------------------------------
sec('1. LOAD & CLEAN')
df = pd.read_csv('Customer Segmentation Test DS4BC FHK_Dataset.csv', sep=';', decimal=',')
N = len(df)
for col in ['LastPaymentDate','PenultimatePaymentDate','Date of Birth']:
    df[col] = pd.to_datetime(df[col], format='%d.%m.%Y', errors='coerce')
REF = pd.Timestamp('2019-12-31')
YEARS = [2015,2016,2017,2018,2019]
COUNT = [f'COUNT{y}' for y in YEARS]
SUM = [f'SUM{y}' for y in YEARS]
MERCH = ['MERCHANDISE2015','MERCHANDISE2016','MERCHANDIESE2017','MERCHANDIESE2018','MERCHANDISE2019']

# core features
df['Recency'] = (REF - df['LastPaymentDate']).dt.days.clip(lower=0)
df['Frequency'] = df[COUNT].sum(axis=1)
df['Monetary'] = df[SUM].sum(axis=1)
df['Avg_Donation'] = np.where(df['Frequency']>0, df['Monetary']/df['Frequency'], 0)
df['Active_Years'] = (df[COUNT]>0).sum(axis=1)
df['Merch_Buyer'] = (df[MERCH].sum(axis=1) > 0).astype(int)
age_median = ((REF - df['Date of Birth']).dt.days/365.25).median()
df['Age'] = ((REF - df['Date of Birth']).dt.days/365.25).fillna(age_median)
df['Age_Unknown'] = df['Date of Birth'].isna().astype(int)
df['Postcode_Region'] = df['Postcode'].astype(str).str[0]
df.loc[~df['Postcode_Region'].isin(list('123456789')), 'Postcode_Region'] = 'Unknown'

# yearly activity flags
for y in YEARS:
    df[f'active_{y}'] = (df[f'COUNT{y}'] > 0).astype(int)
df['Last_Active_Year'] = 0
for y in YEARS:
    df.loc[df[f'active_{y}']==1, 'Last_Active_Year'] = y
df['First_Active_Year'] = 0
for y in reversed(YEARS):
    df.loc[df[f'active_{y}']==1, 'First_Active_Year'] = y

# trend (simple)
df['Sum_Trend'] = df[SUM].apply(lambda r: np.polyfit(YEARS, r.values, 1)[0], axis=1)
lo,hi = df['Sum_Trend'].quantile([0.01,0.99])
df['Sum_Trend'] = df['Sum_Trend'].clip(lo,hi)

print(f'Records: {N:,}')
print(f'Total revenue 2015-2019: €{df["Monetary"].sum():,.0f}')
print(f'Future-dated last payments clipped: {(REF - pd.to_datetime(df["LastPaymentDate"], errors="coerce")).dt.days.lt(0).sum()}')

# ------------------------------------------------------------
# 2. INSIGHT 1: REVENUE VOLATILITY ANATOMY
# ------------------------------------------------------------
sec('2. REVENUE VOLATILITY ANATOMY')

def band(x):
    if x <= 0: return 'No gift'
    if x <= 50: return '€1-50'
    if x <= 200: return '€51-200'
    if x <= 1000: return '€201-1,000'
    return '€1,000+ (mega)'

band_order = ['€1-50','€51-200','€201-1,000','€1,000+ (mega)']
annual = []
for y in YEARS:
    s = f'SUM{y}'; c = f'COUNT{y}'
    active = df[df[c]>0]
    row = {'Year':y, 'Active_Donors':len(active), 'Revenue':df[s].sum(),
           'Avg_Gift_Per_Active': df[s].sum()/len(active), 'Median_Annual':active[s].median()}
    for b in band_order:
        mask = df[s].apply(band)==b
        row[f'rev_{b}'] = df.loc[mask,s].sum()
        row[f'n_{b}'] = mask.sum()
    annual.append(row)
annual = pd.DataFrame(annual)
print(annual[['Year','Active_Donors','Revenue','Avg_Gift_Per_Active']].to_string(index=False))

# Mega-gift concentration in 2019
top20_2019 = df.nlargest(20,'SUM2019')['SUM2019'].sum()
mega_2019 = df.loc[df['SUM2019']>1000,'SUM2019'].sum()
n_mega_2019 = (df['SUM2019']>1000).sum()
print(f'\n2019: top 20 donors = €{top20_2019:,.0f} ({top20_2019/df["SUM2019"].sum()*100:.1f}% of 2019 revenue)')
print(f'2019: {n_mega_2019} donors >€1000 = €{mega_2019:,.0f} ({mega_2019/df["SUM2019"].sum()*100:.1f}%)')

# Base revenue (excluding mega)
annual['Base_Revenue_<=1000'] = annual['rev_€1-50'] + annual['rev_€51-200'] + annual['rev_€201-1,000']
annual['Mega_Revenue'] = annual['rev_€1,000+ (mega)']
print('\nBase vs mega revenue:')
print(annual[['Year','Base_Revenue_<=1000','Mega_Revenue','Revenue']].to_string(index=False))

# ------------------------------------------------------------
# 3. INSIGHT 2: DONOR PIPELINE (ACQUISITION / RETENTION / LOSS)
# ------------------------------------------------------------
sec('3. DONOR PIPELINE')

pipeline = []
prev_active = set()
for y in YEARS:
    active_ids = set(df.loc[df[f'active_{y}']==1,'Customer Number'])
    new = active_ids - prev_active if y!=YEARS[0] else active_ids
    retained = active_ids & prev_active
    lapsed = prev_active - active_ids
    # "new" in 2015 means first observed active (we don't know before 2015)
    if y == 2015:
        new_count = len(active_ids)  # all active in 2015 treated as baseline cohort
        retained_count = 0
        reactivated = set()
    else:
        # distinguish truly new (first active year == y) vs reactivated
        first_y = set(df.loc[df['First_Active_Year']==y,'Customer Number']) & active_ids
        reactivated = active_ids - prev_active - first_y
        new_count = len(first_y)
        retained_count = len(retained)
    lapsed_count = len(lapsed) if y!=YEARS[0] else 0
    pipeline.append({
        'Year': y,
        'Active': len(active_ids),
        'New': new_count,
        'Retained': retained_count,
        'Reactivated': len(reactivated) if y!=YEARS[0] else 0,
        'Lapsed_from_prev': lapsed_count,
        'Revenue': df[f'SUM{y}'].sum(),
    })
    prev_active = active_ids
pipeline = pd.DataFrame(pipeline)
print(pipeline.to_string(index=False))

# Lost 2015 donors
gave2015_not2019 = df[(df['active_2015']==1) & (df['active_2019']==0)]
print(f'\nDonors active in 2015 but NOT in 2019: {len(gave2015_not2019):,} ({len(gave2015_not2019)/df["active_2015"].sum()*100:.1f}% of 2015 base)')
print(f'Their 2015 revenue: €{gave2015_not2019["SUM2015"].sum():,.0f}')
print(f'Their total 2015-2019 revenue: €{gave2015_not2019["Monetary"].sum():,.0f}')

# ------------------------------------------------------------
# 4. RFM (REQUIRED) + KMEANS (REQUIRED)
# ------------------------------------------------------------
sec('4. RFM SEGMENTATION (tie-aware)')

def score_quintile(series, reverse=False):
    pct = series.rank(method='average', pct=True)
    labels = [5,4,3,2,1] if reverse else [1,2,3,4,5]
    return pd.cut(pct, bins=[0,0.2,0.4,0.6,0.8,1.01], labels=labels, include_lowest=True).astype(int)

df['R_Score'] = score_quintile(df['Recency'], reverse=True)
df['F_Score'] = score_quintile(df['Frequency'])
df['M_Score'] = score_quintile(df['Monetary'])
df['RFM_Score'] = df['R_Score']+df['F_Score']+df['M_Score']

def rfm_segment(r,f,m):
    if r>=4 and f>=4 and m>=4: return 'Champions'
    if r>=3 and f>=4 and m>=3: return 'Loyal'
    if r>=4 and f>=3 and m>=3: return 'Loyal'
    if r>=4 and f<=2 and m>=2: return 'Potential Loyalist'
    if r>=4 and f<=2 and m==1: return 'New Donors'
    if r==3 and f<=2 and m<=2: return 'Promising'
    if r==3 and f>=3 and m<=2: return 'Need Attention'
    if r<=2 and f>=4 and m>=4: return 'Cannot Lose Them'
    if r<=2 and f>=3 and m>=3: return 'At Risk'
    if r<=2 and f>=3 and m<=2: return 'At Risk'
    if r<=2 and f<=2 and m>=2: return 'About to Sleep'
    if r<=2 and f<=2 and m==1: return 'Hibernating'
    if r<=2 and f>=3: return 'At Risk'
    if r>=3 and f<=2: return 'Promising'
    return 'Need Attention'
df['RFM_Segment'] = [rfm_segment(r,f,m) for r,f,m in zip(df['R_Score'],df['F_Score'],df['M_Score'])]

rfm = df.groupby('RFM_Segment').agg(N=('Customer Number','count'),R=('Recency','mean'),
    F=('Frequency','mean'),M=('Monetary','mean'),Rev=('Monetary','sum'),Age=('Age','mean')).round(2)
rfm['Pct_N'] = (rfm['N']/N*100).round(1)
rfm['Pct_Rev'] = (rfm['Rev']/df['Monetary'].sum()*100).round(1)
rfm = rfm.sort_values('Rev', ascending=False)
print(rfm[['N','Pct_N','R','F','M','Pct_Rev']].to_string())

sec('4b. K-MEANS (winsorized, validated)')
feat = ['Recency','Frequency','Monetary','Avg_Donation','Active_Years','Merch_Buyer','Sum_Trend','Age','Age_Unknown']
X = df[feat].copy()
for col in feat:
    lo,hi = X[col].quantile([0.01,0.99]); X[col]=X[col].clip(lo,hi)
scaler = RobustScaler(); Xs = scaler.fit_transform(X)
sample = np.random.choice(len(Xs), 50000, replace=False)
rows=[]
for k in range(2,8):
    km=KMeans(n_clusters=k,random_state=42,n_init=10).fit(Xs[sample])
    lab=km.labels_
    rows.append({'k':k,'sil':silhouette_score(Xs[sample],lab),'ch':calinski_harabasz_score(Xs[sample],lab),'db':davies_bouldin_score(Xs[sample],lab)})
val=pd.DataFrame(rows)
print(val.to_string(index=False))
# pick k>=3 with best avg rank
val3=val[val['k']>=3].copy()
for col,asc in [('sil',False),('ch',False),('db',True)]: val3[col+'_r']=val3[col].rank(ascending=asc)
val3['avg']=val3[['sil_r','ch_r','db_r']].mean(axis=1)
best_k=int(val3.loc[val3['avg'].idxmin(),'k'])
print('Selected k=',best_k)
km=KMeans(n_clusters=best_k,random_state=42,n_init=20).fit(Xs)
df['KMeans_Cluster']=km.labels_
# stability
aris=[]
for i in range(15):
    idx=np.random.choice(len(Xs),30000,replace=False)
    km2=KMeans(n_clusters=best_k,random_state=100+i,n_init=5).fit(Xs[idx])
    aris.append(adjusted_rand_score(km.labels_[idx], km2.labels_))
print(f'Bootstrap ARI mean={np.mean(aris):.3f} std={np.std(aris):.3f}')

km_stats=df.groupby('KMeans_Cluster').agg(N=('Customer Number','count'),R=('Recency','mean'),F=('Frequency','mean'),M=('Monetary','mean'),Age=('Age','mean'),Rev=('Monetary','sum')).round(1)
km_stats['Pct_N']=(km_stats['N']/N*100).round(1); km_stats['Pct_Rev']=(km_stats['Rev']/df['Monetary'].sum()*100).round(1)
print(km_stats.to_string())

# ------------------------------------------------------------
# 5. INSIGHT 3: HIDDEN HIGH-POTENTIAL DONORS (ACTION SEGMENTS)
# ------------------------------------------------------------
sec('5. ACTIONABLE OPPORTUNITY SEGMENTS')

# Define mutually exclusive action segments with clear business logic
# Priority order matters (first match wins)
def action_segment(row):
    r,f,m,ay,rec,last = row['R_Score'],row['F_Score'],row['Monetary'],row['Active_Years'],row['Recency'],row['Last_Active_Year']
    avg = row['Avg_Donation']
    # 1. Mega / Major donors (top value) - protect at all costs
    if m >= 1500 or (row['M_Score']==5 and m>=500):
        if rec <= 365:
            return 'A1. Active Major Donors'
        else:
            return 'A2. Lapsed Major Donors (Win-back)'
    # 2. Lapsed high-value (was meaningful, now gone)
    if row['M_Score']>=4 and rec > 365:
        return 'A3. Lapsed High-Value'
    # 3. Slipping loyalists (multi-year, gave recently but not 2019 or clearly declining)
    if ay >= 3 and last <= 2018 and m >= 100:
        return 'A4. Slipping Loyalists (save now)'
    # 4. Frequent small givers - upgrade potential
    if f >= 15 and avg <= 35 and rec <= 730:
        return 'A5. Frequent Small Givers (upgrade)'
    # 5. Recent promising (recent, low freq but decent or new)
    if rec <= 365 and f <= 3 and m >= 30:
        return 'A6. Recent Light Donors (2nd gift)'
    if rec <= 365 and f <= 3 and m < 30:
        return 'A7. New/Recent Micro Donors'
    # 6. Mid-value active
    if rec <= 730 and m >= 60:
        return 'B1. Active Mid-Value'
    # 7. Dormant low
    if rec > 730 and m < 60:
        return 'C2. Dormant Low-Value (suppress)'
    # 8. Dormant mid
    if rec > 730:
        return 'C1. Dormant Mid-Value (low-cost reactivation)'
    # 9. Remaining active low
    return 'B2. Active Low-Value (automate)'

# Use a vectorized-ish approach for speed
def assign_action(df):
    seg = pd.Series('B2. Active Low-Value (automate)', index=df.index)
    r,f,m,ay,rec,last,avg = df['R_Score'],df['F_Score'],df['Monetary'],df['Active_Years'],df['Recency'],df['Last_Active_Year'],df['Avg_Donation']
    ms = df['M_Score']
    # apply from lowest to highest priority (so higher priority overwrites)
    seg[(rec > 730)] = 'C1. Dormant Mid-Value (low-cost reactivation)'
    seg[(rec > 730) & (m < 60)] = 'C2. Dormant Low-Value (suppress)'
    seg[(rec <= 730) & (m >= 60)] = 'B1. Active Mid-Value'
    seg[(rec <= 365) & (f <= 3) & (m < 30)] = 'A7. New/Recent Micro Donors'
    seg[(rec <= 365) & (f <= 3) & (m >= 30)] = 'A6. Recent Light Donors (2nd gift)'
    seg[(f >= 15) & (avg <= 35) & (rec <= 730)] = 'A5. Frequent Small Givers (upgrade)'
    seg[(ay >= 3) & (last <= 2018) & (m >= 100)] = 'A4. Slipping Loyalists (save now)'
    seg[(ms >= 4) & (rec > 365)] = 'A3. Lapsed High-Value'
    seg[(m >= 1500) | ((ms==5) & (m>=500))] = 'A2. Lapsed Major Donors (Win-back)'
    seg[((m >= 1500) | ((ms==5) & (m>=500))) & (rec <= 365)] = 'A1. Active Major Donors'
    return seg

df['Action_Segment'] = assign_action(df)

act = df.groupby('Action_Segment').agg(
    N=('Customer Number','count'),
    Revenue=('Monetary','sum'),
    Avg_M=('Monetary','mean'),
    Med_M=('Monetary','median'),
    Avg_R=('Recency','mean'),
    Avg_F=('Frequency','mean'),
    Avg_Age=('Age','mean'),
    Merch_Pct=('Merch_Buyer','mean'),
    Active_2019=('active_2019','mean'),
    Pct_5yr=('Active_Years', lambda x: (x==5).mean()),
).round(2)
act['Pct_N'] = (act['N']/N*100).round(2)
act['Pct_Rev'] = (act['Revenue']/df['Monetary'].sum()*100).round(2)
act = act.sort_values(['Revenue'], ascending=False)
print(act[['N','Pct_N','Revenue','Pct_Rev','Avg_M','Avg_R','Avg_F','Active_2019']].to_string())

# Opportunity sizing: "hidden potential" = lapsed high-value + slipping loyalists + frequent small givers + recent light
hidden = ['A2. Lapsed Major Donors (Win-back)','A3. Lapsed High-Value','A4. Slipping Loyalists (save now)','A5. Frequent Small Givers (upgrade)','A6. Recent Light Donors (2nd gift)']
hidden_df = df[df['Action_Segment'].isin(hidden)]
print(f'\nHidden high-potential pool: {len(hidden_df):,} donors, €{hidden_df["Monetary"].sum():,.0f} historical revenue ({hidden_df["Monetary"].sum()/df["Monetary"].sum()*100:.1f}%)')

# ------------------------------------------------------------
# 6. OUTREACH PRIORITY SCORING
# ------------------------------------------------------------
sec('6. OUTREACH PRIORITY')

# Score each action segment: priority = value_at_stake * reachability * urgency
# Simple transparent scoring (0-100)
priority = {
    'A1. Active Major Donors':              {'priority':100,'action':'Personal RM + legacy/major-gift ask','urgency':'Immediate','channel':'Phone/Visit','kpi':'Retain 95%, upgrade 15%'},
    'A2. Lapsed Major Donors (Win-back)':   {'priority':95, 'action':'Personal win-back call, bespoke impact report','urgency':'Immediate','channel':'Phone/Visit','kpi':'Win back 15% = recover €X00k+'},
    'A4. Slipping Loyalists (save now)':    {'priority':88, 'action':'"We miss you" + matching-gift offer before lapse deepens','urgency':'This quarter','channel':'Phone+Email','kpi':'Save 25% from lapsing'},
    'A3. Lapsed High-Value':                {'priority':82, 'action':'Segmented win-back series, survey for reason','urgency':'This quarter','channel':'Email+Mail','kpi':'Reactivate 10%'},
    'A5. Frequent Small Givers (upgrade)':  {'priority':75, 'action':'Recurring-gift upgrade (€5-10/mo) + merch bundle','urgency':'Next quarter','channel':'Email+Digital','kpi':'20% convert to monthly'},
    'A6. Recent Light Donors (2nd gift)':   {'priority':70, 'action':'2nd-gift journey within 60 days, show impact','urgency':'Next 60 days','channel':'Email+SMS','kpi':'35% make 2nd gift'},
    'B1. Active Mid-Value':                 {'priority':55, 'action':'Regular nurture + annual upgrade ask','urgency':'Ongoing','channel':'Email','kpi':'Maintain, 10% upgrade'},
    'A7. New/Recent Micro Donors':          {'priority':45, 'action':'Welcome series, low-friction 2nd ask','urgency':'Next 60 days','channel':'Email','kpi':'25% make 2nd gift'},
    'C1. Dormant Mid-Value (low-cost reactivation)': {'priority':30,'action':'Low-cost digital reactivation campaign','urgency':'Opportunistic','channel':'Email only','kpi':'5% reactivate'},
    'B2. Active Low-Value (automate)':      {'priority':25, 'action':'Automated newsletter, annual appeal','urgency':'Ongoing','channel':'Automated email','kpi':'Reduce cost-to-serve'},
    'C2. Dormant Low-Value (suppress)':     {'priority':5,  'action':'Suppress from paid campaigns; annual postal only if cheap','urgency':'None','channel':'None/Annual','kpi':'Save mailing cost'},
}

prio_rows=[]
for seg, meta in priority.items():
    if seg in act.index:
        row = act.loc[seg]
        prio_rows.append({'Action_Segment':seg, **meta, 'N':int(row['N']), 'Revenue_EUR':row['Revenue'],
                          'Pct_Revenue':row['Pct_Rev'], 'Avg_Recency_Days':row['Avg_R'], 'Avg_Frequency':row['Avg_F']})
prio = pd.DataFrame(prio_rows).sort_values('priority', ascending=False)
prio.to_csv('outreach_priority.csv', index=False, sep=';', decimal=',')
print(prio[['Action_Segment','priority','N','Revenue_EUR','Pct_Revenue','urgency','action']].to_string(index=False))

# ------------------------------------------------------------
# 7. VISUALIZATIONS
# ------------------------------------------------------------
sec('7. VISUALIZATIONS')

# --- V1: INSIGHT DASHBOARD (the main story) ---
fig = plt.figure(figsize=(20, 13))
gs = gridspec.GridSpec(3, 4, hspace=0.45, wspace=0.35)
fig.text(0.5, 0.97, 'DONOR INSIGHTS: Where Revenue Comes From & Who to Contact Next',
         ha='center', fontsize=20, fontweight='bold', color=C['dark'])
fig.text(0.5, 0.945, 'DS4BC FHK | 406,734 donors | 2015-2019 | Focus: outreach prioritization & hidden potential',
         ha='center', fontsize=11, color=C['gray'])

# KPI row (as text)
kpis = [
    ('Total Revenue', f'€{df["Monetary"].sum()/1e6:.1f}M', C['blue']),
    ('2019 Revenue', f'€{df["SUM2019"].sum()/1e6:.1f}M', C['orange']),
    ('2019 mega-gift share', f'{mega_2019/df["SUM2019"].sum()*100:.0f}%', C['red']),
    ('Active donors 2015→2019', f'{int(pipeline.loc[0,"Active"]/1000)}k→{int(pipeline.loc[4,"Active"]/1000)}k', C['red']),
    ('New donors / year', f'{int(pipeline.loc[1,"New"]/1000)}k→{int(pipeline.loc[4,"New"]/1000)}k', C['red']),
    ('Lost since 2015', f'{len(gave2015_not2019)/1000:.0f}k', C['purple']),
    ('Hidden-potential pool', f'{len(hidden_df)/1000:.1f}k', C['green']),
    ('Hidden-pool revenue', f'€{hidden_df["Monetary"].sum()/1e6:.1f}M', C['green']),
]
for i,(label,kpi_val,color) in enumerate(kpis):
    x = 0.07 + (i%4)*0.235
    y = 0.90 - (i//4)*0.055
    fig.text(x, y, kpi_val, ha='left', va='center', fontsize=18, fontweight='bold', color=color)
    fig.text(x, y-0.022, label, ha='left', va='center', fontsize=8.5, color=C['gray'])
# hide row-0 axes (we used text instead)
for i in range(4):
    ax = fig.add_subplot(gs[0,i]); ax.axis('off')

# Revenue anatomy
ax = fig.add_subplot(gs[1, 0:2])
bottom = np.zeros(len(YEARS))
colors_band = [C['teal'], C['blue'], C['orange'], C['red']]
for b,col in zip(band_order, colors_band):
    vals = annual[f'rev_{b}'].values/1e6
    ax.bar([str(y) for y in YEARS], vals, bottom=bottom, label=b, color=col, alpha=0.9)
    bottom += vals
ax.plot([str(y) for y in YEARS], annual['Base_Revenue_<=1000'].values/1e6, 'ko--', lw=1.5, label='Base revenue (≤€1000)')
ax.set_ylabel('Revenue (€M)')
ax.set_title('Revenue Anatomy: Volatility Is Driven by Mega-Gifts (>€1000)')
ax.legend(fontsize=8, loc='upper left')
for i,y in enumerate(YEARS):
    ax.text(i, annual['Revenue'].values[i]/1e6 + 0.3, f"€{annual['Revenue'].values[i]/1e6:.1f}M", ha='center', fontsize=9)

# Donor pipeline
ax = fig.add_subplot(gs[1, 2:4])
x = np.arange(len(YEARS))
ax.bar(x, pipeline['Active'], color=C['blue'], alpha=0.25, label='Active total')
ax.bar(x, pipeline['New'], color=C['green'], alpha=0.9, label='New (first-time)')
ax.bar(x, pipeline['Retained'], bottom=pipeline['New'], color=C['teal'], alpha=0.8, label='Retained')
ax.bar(x, pipeline['Reactivated'], bottom=pipeline['New']+pipeline['Retained'], color=C['orange'], alpha=0.8, label='Reactivated')
ax.plot(x, pipeline['Active'], 'ko-', lw=1.5)
ax.set_xticks(x); ax.set_xticklabels(YEARS)
ax.set_ylabel('Donors')
ax.set_title('Donor Pipeline: Acquisition Collapses, Base Shrinks')
ax.legend(fontsize=8)
for i,row in pipeline.iterrows():
    ax.text(i, row['Active']+3000, f"{int(row['Active']/1000)}k", ha='center', fontsize=9)

# Opportunity map (bubble)
ax = fig.add_subplot(gs[2, 0:2])
plot_segs = act.reset_index()
# size by N, x=avg recency (inverted), y=avg monetary
colors_map = []
for s in plot_segs['Action_Segment']:
    if s.startswith('A1'): colors_map.append(C['green'])
    elif s.startswith('A2') or s.startswith('A3') or s.startswith('A4'): colors_map.append(C['red'])
    elif s.startswith('A5') or s.startswith('A6'): colors_map.append(C['orange'])
    elif s.startswith('C2'): colors_map.append(C['light'])
    else: colors_map.append(C['blue'])
ax.scatter(plot_segs['Avg_R'], plot_segs['Avg_M'], s=plot_segs['N']/80, c=colors_map, alpha=0.6, edgecolors='k')
for _,r in plot_segs.iterrows():
    label = r['Action_Segment'].split('. ',1)[1][:28]
    ax.annotate(label, (r['Avg_R'], r['Avg_M']), fontsize=7, xytext=(5,5), textcoords='offset points')
ax.set_xlabel('Avg recency (days) — lower = more recent')
ax.set_ylabel('Avg historical value (€)')
ax.set_title('Opportunity Map (bubble size = # donors)')
ax.axvline(365, color=C['gray'], ls='--', lw=1, alpha=0.6)
ax.text(50, ax.get_ylim()[1]*0.9, 'Recent', fontsize=9, color=C['green'])
ax.text(900, ax.get_ylim()[1]*0.9, 'Lapsed', fontsize=9, color=C['red'])

# Priority table
ax = fig.add_subplot(gs[2, 2:4])
ax.axis('off')
cols = ['Priority','Segment','N','€ Value','% Rev','Action']
cell_text = []
cell_colors = []
for _,r in prio.head(8).iterrows():
    seg = r['Action_Segment'].split('. ',1)[1][:32]
    cell_text.append([int(r['priority']), seg, f"{int(r['N']):,}", f"€{r['Revenue_EUR']/1e6:.2f}M", f"{r['Pct_Revenue']:.1f}%", r['action'][:42]])
    if r['priority']>=80: cell_colors.append(['#fdecea']*6)
    elif r['priority']>=60: cell_colors.append(['#fff8e1']*6)
    else: cell_colors.append(['#f5f5f5']*6)
table = ax.table(cellText=cell_text, colLabels=cols, cellLoc='left', loc='center', cellColours=cell_colors)
table.auto_set_font_size(False); table.set_fontsize(8); table.scale(1,1.4)
ax.set_title('Outreach Priority (top 8 actions)', pad=10)

plt.savefig('insight_dashboard.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print('Saved insight_dashboard.png')

# --- V2: REVENUE VOLATILITY DETAIL ---
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
# stacked share
ax = axes[0]
bottom = np.zeros(len(YEARS))
for b,col in zip(band_order, [C['teal'],C['blue'],C['orange'],C['red']]):
    vals = annual[f'rev_{b}'].values/1e6
    pct = vals / (annual['Revenue'].values/1e6) * 100
    ax.bar([str(y) for y in YEARS], vals, bottom=bottom, label=b, color=col)
    bottom += vals
ax.set_title('Annual Revenue by Gift-Size Band (volatility = mega gifts)')
ax.set_ylabel('Revenue (€M)')
ax.legend(fontsize=8)
# donor counts by band
ax = axes[1]
width=0.18
x=np.arange(len(YEARS))
for i,(b,col) in enumerate(zip(band_order, [C['teal'],C['blue'],C['orange'],C['red']])):
    ax.bar(x + i*width, annual[f'n_{b}'].values/1000, width, label=b, color=col)
ax.set_xticks(x+width*1.5); ax.set_xticklabels(YEARS)
ax.set_ylabel('Donors (thousands)')
ax.set_title('Active Donors by Gift-Size Band (small-donor base shrinks)')
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig('revenue_volatility.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved revenue_volatility.png')

# --- V3: DONOR PIPELINE DETAIL ---
fig, axes = plt.subplots(1,2, figsize=(16,6))
ax=axes[0]
x=np.arange(len(YEARS))
ax.bar(x-0.2, pipeline['New'], width=0.35, label='New donors', color=C['green'])
ax.bar(x+0.2, pipeline['Lapsed_from_prev'], width=0.35, label='Lapsed from prev year', color=C['red'])
ax.set_xticks(x); ax.set_xticklabels(YEARS)
ax.set_ylabel('Donors')
ax.set_title('Acquisition vs Lapse (new donors collapse after 2016)')
ax.legend()
for i,r in pipeline.iterrows():
    ax.text(i-0.2, r['New']+1000, f"{int(r['New']/1000)}k", ha='center', fontsize=8)
    if r['Lapsed_from_prev']>0:
        ax.text(i+0.2, r['Lapsed_from_prev']+1000, f"{int(r['Lapsed_from_prev']/1000)}k", ha='center', fontsize=8)

ax=axes[1]
# cumulative "lost since 2015" revenue impact proxy by last active year
last = df.groupby('Last_Active_Year').agg(N=('Customer Number','count'), Rev=('Monetary','sum')).reset_index()
last = last[last['Last_Active_Year']>0]
colors = [C['red'] if y<2019 else C['green'] for y in last['Last_Active_Year']]
bars = ax.bar(last['Last_Active_Year'].astype(str), last['N']/1000, color=colors)
ax.set_ylabel('Donors (thousands)')
ax.set_title('Last Active Year (red = lapsed before 2019)')
for bar,(_,r) in zip(bars,last.iterrows()):
    ax.text(bar.get_x()+bar.get_width()/2, r['N']/1000+1, f"{int(r['N']/1000)}k\n€{r['Rev']/1e6:.1f}M", ha='center', fontsize=8)
plt.tight_layout()
plt.savefig('donor_pipeline.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved donor_pipeline.png')

# --- V4: HIDDEN HIGH-POTENTIAL DEEP DIVE ---
fig, axes = plt.subplots(2,2, figsize=(16,11))
# 4a: top action segments by revenue
ax=axes[0,0]
s = act.sort_values('Revenue')
colors_s = [C['green'] if i.startswith('A1') else C['red'] if i.startswith(('A2','A3','A4')) else C['orange'] if i.startswith(('A5','A6','A7')) else C['light'] for i in s.index]
ax.barh([i.split('. ',1)[1][:35] for i in s.index], s['Revenue']/1e6, color=colors_s)
ax.set_xlabel('Historical revenue 2015-2019 (€M)')
ax.set_title('Revenue by Action Segment (red/orange = hidden potential)')
for i,(idx,r) in enumerate(s.iterrows()):
    ax.text(r['Revenue']/1e6+0.2, i, f"{int(r['N']):,} donors", va='center', fontsize=7)

# 4b: lapsed high-value profile
ax=axes[0,1]
lhv = df[df['Action_Segment'].isin(['A2. Lapsed Major Donors (Win-back)','A3. Lapsed High-Value','A4. Slipping Loyalists (save now)'])]
bins = [0,100,250,500,1000,2500,5000,10000,50000,1e9]
labels = ['<100','100-250','250-500','500-1k','1k-2.5k','2.5k-5k','5k-10k','10k-50k','50k+']
lhv['val_bin'] = pd.cut(lhv['Monetary'], bins=bins, labels=labels)
vc = lhv['val_bin'].value_counts().reindex(labels).fillna(0)
ax.bar(labels, vc.values, color=C['red'], alpha=0.8)
ax.set_title('Lapsed/Slipping High-Value Donors: value distribution')
ax.set_ylabel('Number of donors')
ax.tick_params(axis='x', rotation=30)
for i,v in enumerate(vc.values):
    if v>0: ax.text(i, v+50, str(int(v)), ha='center', fontsize=7)

# 4c: frequent small givers (upgrade)
ax=axes[1,0]
fsg = df[df['Action_Segment']=='A5. Frequent Small Givers (upgrade)']
ax.scatter(fsg['Frequency'], fsg['Avg_Donation'], alpha=0.15, s=8, color=C['orange'])
ax.set_xlabel('Frequency (total donations 2015-2019)')
ax.set_ylabel('Average donation (€)')
ax.set_title(f'Frequent Small Givers (n={len(fsg):,}, €{fsg["Monetary"].sum()/1e6:.2f}M)\nUpgrade candidates for monthly giving')
ax.axhline(fsg['Avg_Donation'].median(), color=C['gray'], ls='--', lw=1)

# 4d: recent light donors (2nd gift)
ax=axes[1,1]
rld = df[df['Action_Segment']=='A6. Recent Light Donors (2nd gift)']
ax.hist(rld['Monetary'], bins=30, color=C['teal'], alpha=0.8, edgecolor='white')
ax.set_xlabel('Historical value (€)')
ax.set_ylabel('Donors')
ax.set_title(f'Recent Light Donors (n={len(rld):,}) — 2nd-gift opportunity')
ax.axvline(rld['Monetary'].median(), color=C['red'], ls='--', label=f'Median €{rld["Monetary"].median():.0f}')
ax.legend()
plt.tight_layout()
plt.savefig('hidden_potential.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved hidden_potential.png')

# --- V5: OUTREACH PRIORITY MATRIX ---
fig, ax = plt.subplots(figsize=(16, 7))
ax.axis('off')
cols = ['Priority','Action Segment','Donors','Hist. Revenue','% Rev','Avg Recency','Avg Freq','Urgency','Recommended Action','KPI']
cell_text=[]; cell_colors=[]
for _,r in prio.iterrows():
    seg=r['Action_Segment'].split('. ',1)[1]
    cell_text.append([int(r['priority']), seg, f"{int(r['N']):,}", f"€{r['Revenue_EUR']:,.0f}",
                      f"{r['Pct_Revenue']:.1f}%", f"{r['Avg_Recency_Days']:.0f}d", f"{r['Avg_Frequency']:.1f}",
                      r['urgency'], r['action'], r['kpi']])
    if r['priority']>=80: cell_colors.append(['#f9d6d5']*10)
    elif r['priority']>=60: cell_colors.append(['#fff3cd']*10)
    elif r['priority']>=40: cell_colors.append(['#e8f4fd']*10)
    else: cell_colors.append(['#f5f5f5']*10)
tbl = ax.table(cellText=cell_text, colLabels=cols, cellLoc='left', loc='center', cellColours=cell_colors)
tbl.auto_set_font_size(False); tbl.set_fontsize(7.5); tbl.scale(1,1.5)
ax.set_title('Outreach Priority Matrix — Who to Contact, When, and Why', fontsize=14, fontweight='bold', pad=20)
plt.savefig('outreach_priority.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved outreach_priority.png')

# --- V6: VALIDATION (COMPACT) ---
fig, axes = plt.subplots(1,3, figsize=(16,5))
ax=axes[0]
ax.plot(val['k'], val['sil'], 'o-', color=C['green'], label='Silhouette')
ax.plot(val['k'], val['db'], 's--', color=C['red'], label='Davies-Bouldin')
ax.axvline(best_k, color=C['dark'], ls=':', label=f'Selected k={best_k}')
ax.set_title('K-Means Validation'); ax.set_xlabel('k'); ax.legend(fontsize=8)

ax=axes[1]
# RFM x KMeans cross-tab
ct = pd.crosstab(df['RFM_Segment'], df['KMeans_Cluster'], normalize='index')*100
sns.heatmap(ct, annot=True, fmt='.0f', cmap='Blues', ax=ax, cbar_kws={'label':'%'})
ax.set_title('RFM × K-Means (row %)'); ax.set_ylabel('')

ax=axes[2]
# segment size comparison
top = rfm.head(8)['Pct_Rev']
ax.barh(top.index[::-1], top.values[::-1], color=C['blue'], alpha=0.8)
ax.set_xlabel('% of total revenue')
ax.set_title('RFM Revenue Concentration (top segments)')
plt.tight_layout()
plt.savefig('rfm_kmeans_validation.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved rfm_kmeans_validation.png')

# --- EXPORTS ---
sec('8. EXPORTS')
export = ['Customer Number','Gender','Age','Postcode_Region','Recency','Frequency','Monetary','Avg_Donation',
          'Active_Years','Last_Active_Year','First_Active_Year','Merch_Buyer','Sum_Trend',
          'R_Score','F_Score','M_Score','RFM_Score','RFM_Segment','KMeans_Cluster','Action_Segment'] + COUNT + SUM
df[export].to_csv('segmentation_results_v3.csv', index=False, sep=';', decimal=',')
rfm.to_csv('rfm_summary_v3.csv', sep=';', decimal=',')
km_stats.to_csv('kmeans_summary_v3.csv', sep=';', decimal=',')
act.to_csv('action_segment_summary.csv', sep=';', decimal=',')
prio.to_csv('outreach_priority.csv', index=False, sep=';', decimal=',')

with open('insight_log.txt','w') as f:
    f.write(f'total_revenue={df["Monetary"].sum():.2f}\n')
    f.write(f'active_2015={int(pipeline.loc[0,"Active"])}\n')
    f.write(f'active_2019={int(pipeline.loc[4,"Active"])}\n')
    f.write(f'new_2016={int(pipeline.loc[1,"New"])}\n')
    f.write(f'new_2019={int(pipeline.loc[4,"New"])}\n')
    f.write(f'lost_2015_not_2019={len(gave2015_not2019)}\n')
    f.write(f'lost_2015_not_2019_rev2015={gave2015_not2019["SUM2015"].sum():.2f}\n')
    f.write(f'top20_2019_share={top20_2019/df["SUM2019"].sum():.4f}\n')
    f.write(f'mega_2019_share={mega_2019/df["SUM2019"].sum():.4f}\n')
    f.write(f'mega_2019_n={n_mega_2019}\n')
    f.write(f'hidden_pool_n={len(hidden_df)}\n')
    f.write(f'hidden_pool_rev={hidden_df["Monetary"].sum():.2f}\n')
    f.write(f'best_k={best_k}\n')
    f.write(f'bootstrap_ari_mean={np.mean(aris):.4f}\n')
print('Exported v3 outputs')
sec('DONE')

"""
Customer Segmentation Analysis v4 - Evidence, 3D views and a validated propensity model
=========================================================================================
Non-profit fundraising (DS4BC FHK).  Run from this directory:

    python3 customer_segmentation_analysis_v4.py

What v4 adds on top of v3 (v1-v3 are preserved untouched):
  * Data audit that corrects several v3 assumptions (see section 1).
  * Required methods kept: RFM (tie-aware) + K-Means (log-scaled, validated).
  * Clean Value x Lifecycle matrix (mutually exclusive, no rule-override ordering).
  * New evidence-based analyses: concentration (Lorenz), revenue bridges,
    cohort retention, retention drivers, first-time vs returning donors.
  * 3D graphics (static PNG + interactive HTML) for RFM cube, K-Means space,
    Value x Lifecycle bars and cohort retention.
  * Out-of-time validated gift-propensity model -> expected-value ranking.

Every number quoted in README.md is written to v4_insight_log.txt by this script.
All outputs are prefixed v4_ so nothing from v1-v3 is overwritten.
"""

import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers the 3d projection)
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (silhouette_score, calinski_harabasz_score, davies_bouldin_score,
                             adjusted_rand_score, normalized_mutual_info_score, roc_auc_score)
import plotly.graph_objects as go
import seaborn as sns

warnings.filterwarnings('ignore')
SEED = 42
np.random.seed(SEED)

plt.rcParams.update({
    'figure.facecolor': 'white', 'axes.facecolor': 'white', 'axes.grid': True,
    'grid.alpha': 0.25, 'grid.color': '#cccccc', 'font.size': 10,
    'axes.titlesize': 12, 'axes.titleweight': 'bold', 'axes.labelsize': 10,
    'figure.titlesize': 15, 'figure.titleweight': 'bold',
})
C = {'blue': '#2E5E8C', 'orange': '#E8A33D', 'green': '#3A9D5D', 'red': '#C0392B',
     'purple': '#8E44AD', 'teal': '#16A085', 'gray': '#7F8C8D', 'dark': '#2C3E50', 'light': '#BDC3C7'}

LOG = []


def log(key, value):
    """Record a machine-readable KPI (written to v4_insight_log.txt)."""
    LOG.append(f'{key}={value}')


def sec(t):
    print('\n' + '=' * 72 + '\n' + t + '\n' + '=' * 72)


def save(fig, name):
    fig.savefig(name, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('Saved', name)


# ----------------------------------------------------------------------------
# 1. LOAD, AUDIT, FEATURES
# ----------------------------------------------------------------------------
sec('1. LOAD, AUDIT, FEATURES')
df = pd.read_csv('Customer Segmentation Test DS4BC FHK_Dataset.csv', sep=';', decimal=',', low_memory=False)
N = len(df)
assert df['Customer Number'].is_unique
for col in ['LastPaymentDate', 'PenultimatePaymentDate', 'Date of Birth']:
    df[col] = pd.to_datetime(df[col], format='%d.%m.%Y', errors='coerce')

REF = pd.Timestamp('2019-12-31')            # end of the yearly COUNT/SUM window
YEARS = [2015, 2016, 2017, 2018, 2019]
COUNT = [f'COUNT{y}' for y in YEARS]
SUM = [f'SUM{y}' for y in YEARS]
MERCH = {2015: 'MERCHANDISE2015', 2016: 'MERCHANDISE2016', 2017: 'MERCHANDIESE2017',   # sic (source typo)
         2018: 'MERCHANDIESE2018', 2019: 'MERCHANDISE2019'}

# Audit finding (verified): 100% of COUNT2015 values are even (min 2) vs ~29% even in 2016-2019, and halved
# COUNT2015 reproduces the 2016-2019 gift-count distribution (1 gift: 55% vs ~57%, 2: 19% vs 19%, ...).
# -> COUNT2015 is almost certainly booked twice.  We halve it (switchable) so Frequency is comparable across years.
# SUM columns are unaffected.  v1-v3 used the raw (doubled) value.
HALVE_2015_COUNT = True
c15 = df['COUNT2015']
assert (c15[c15 > 0] % 2 == 0).all(), 'COUNT2015 no longer all-even: re-check the halving assumption'
df['COUNT2015_raw'] = c15
if HALVE_2015_COUNT:
    df['COUNT2015'] = c15 / 2
log('count2015_all_even', True)
log('count2015_even_share_2016', round((df.loc[df['COUNT2016'] > 0, 'COUNT2016'] % 2 == 0).mean(), 4))
log('halve_2015_count', HALVE_2015_COUNT)

for y in YEARS:
    df[f'active_{y}'] = (df[f'COUNT{y}'] > 0).astype(int)

df['Frequency'] = df[COUNT].sum(axis=1)
df['Monetary'] = df[SUM].sum(axis=1)
df['Avg_Gift'] = np.where(df['Frequency'] > 0, df['Monetary'] / df['Frequency'], 0.0)
df['Active_Years'] = df[[f'active_{y}' for y in YEARS]].sum(axis=1)
df['Merch_Buyer'] = (df[list(MERCH.values())].sum(axis=1) > 0).astype(int)

df['Last_Active_Year'] = 0
for y in YEARS:
    df.loc[df[f'active_{y}'] == 1, 'Last_Active_Year'] = y
df['First_Active_Year'] = 0
for y in reversed(YEARS):
    df.loc[df[f'active_{y}'] == 1, 'First_Active_Year'] = y

# Audit finding: LastPaymentDate extends into Jan-Feb 2020 -> the extract is from ~mid Feb 2020.
data_end = df['LastPaymentDate'].max()
df['Gave_2020'] = (df['LastPaymentDate'] >= '2020-01-01').astype(int)
df['Recency'] = (REF - df['LastPaymentDate']).dt.days.clip(lower=0)

# Age: implausible birth dates (<18 or >100 years at REF) are treated as unknown, not imputed.
age_raw = (REF - df['Date of Birth']).dt.days / 365.25
df['Age'] = age_raw.where((age_raw >= 18) & (age_raw <= 100))
df['Age_Known'] = df['Age'].notna().astype(int)

df['Region_Digit'] = df['Postcode'].astype(str).str[0]
REGION = {'1': 'Vienna (1xxx)', '2': 'Lower Austria East (2xxx)', '3': 'Lower Austria West (3xxx)',
          '4': 'Upper Austria (4xxx)', '5': 'Salzburg (5xxx)', '6': 'Tyrol/Vorarlberg (6xxx)',
          '7': 'Burgenland (7xxx)', '8': 'Styria (8xxx)', '9': 'Carinthia (9xxx)'}
df['Region'] = df['Region_Digit'].map(REGION).fillna('Unknown')

total_rev = df['Monetary'].sum()
print(f'Records {N:,} | revenue 2015-2019 EUR {total_rev:,.0f}')
print(f'Gender values: {df["Gender"].value_counts(dropna=False).to_dict()}')
print(f'LastPaymentDate range: {df["LastPaymentDate"].min().date()} .. {data_end.date()}')
print(f'Payments dated 2020: {df["Gave_2020"].sum():,}  (all between Jan 1 and {data_end.date()})')
print(f'Birth dates implausible (<18 or >100): {(age_raw.notna() & df["Age"].isna()).sum():,}; missing: {df["Date of Birth"].isna().sum():,}')

log('records', N)
log('total_revenue_2015_2019', round(total_rev, 2))
log('last_payment_date_max', data_end.date())
log('gave_2020_n', int(df['Gave_2020'].sum()))
log('gender_family_n', int((df['Gender'] == 'family').sum()))
log('age_unknown_n', int(df['Age'].isna().sum()))
log('age_implausible_n', int((age_raw.notna() & df['Age'].isna()).sum()))

# Consistency check between yearly activity and LastPaymentDate (shows sporadic-only COUNT/SUM)
mismatch = ((df['Last_Active_Year'] != df['LastPaymentDate'].dt.year) & (df['Gave_2020'] == 0)).sum()
print(f'Donors whose last COUNT>0 year differs from LastPaymentDate year (excl. 2020 payers): {mismatch:,}')
log('lastpayment_year_mismatch_excl_2020', int(mismatch))

# ----------------------------------------------------------------------------
# 2. INSIGHT: CONCENTRATION (LORENZ / TOP SHARES)
# ----------------------------------------------------------------------------
sec('2. CONCENTRATION')
m_sorted = np.sort(df['Monetary'].values)[::-1]
cum_share = np.cumsum(m_sorted) / m_sorted.sum()
top_share = {p: cum_share[int(N * p) - 1] for p in [0.001, 0.01, 0.05, 0.20]}
asc = m_sorted[::-1]
cum_asc = np.cumsum(asc)
gini = 1 - 2 * cum_asc.sum() / (cum_asc[-1] * N) + 1 / N
for p, v in top_share.items():
    print(f'Top {p * 100:g}% of donors ({int(N * p):,}) = {v * 100:.1f}% of 5-year revenue')
print(f'Gini coefficient: {gini:.3f}')
for p, v in top_share.items():
    log(f'top_{str(p * 100).replace(".", "_")}pct_share', round(v, 4))
log('gini', round(gini, 4))
bottom50_share = np.sort(df['Monetary'].values)[:N // 2].sum() / total_rev
print(f'Bottom 50% of donors = {bottom50_share * 100:.1f}% of revenue')
log('bottom_50pct_share', round(bottom50_share, 4))
log('median_donor_5yr_value', round(df['Monetary'].median(), 2))
# a "typical" donor
active19 = df[df['active_2019'] == 1]
log('median_gift_2019_active_donor', round(active19['SUM2019'].median(), 2))
log('share_active_2019_giving_le_50', round((active19['SUM2019'] <= 50).mean(), 4))

# ----------------------------------------------------------------------------
# 3. INSIGHT: REVENUE BRIDGES (where does the year-on-year change come from?)
# ----------------------------------------------------------------------------
sec('3. REVENUE BRIDGES')
MEGA_T = 10000


def bridge(y0, y1):
    s0, s1 = df[f'SUM{y0}'], df[f'SUM{y1}']
    a0, a1 = df[f'active_{y0}'] == 1, df[f'active_{y1}'] == 1
    mega = (s0 > MEGA_T) | (s1 > MEGA_T)
    d = s1 - s0
    parts = {
        'Lost donors': -s0[a0 & ~a1 & ~mega].sum(),
        'Retained: gave less': d[a0 & a1 & ~mega & (d < 0)].sum(),
        'Retained: gave more': d[a0 & a1 & ~mega & (d > 0)].sum(),
        'New / returning': s1[~a0 & a1 & ~mega].sum(),
        f'Mega donors (>EUR {MEGA_T:,} in either year)': d[mega].sum(),
    }
    out = {'y0': y0, 'y1': y1, 'rev0': s0.sum(), 'rev1': s1.sum(), 'parts': parts, 'n_mega': int(mega.sum())}
    assert abs(out['rev0'] + sum(parts.values()) - out['rev1']) < 1e-3, 'bridge does not reconcile'
    return out


bridges = {(a, b): bridge(a, b) for a, b in zip(YEARS[:-1], YEARS[1:])}
for (a, b), br in bridges.items():
    print(f'\n{a} -> {b}: EUR {br["rev0"] / 1e6:.2f}M -> EUR {br["rev1"] / 1e6:.2f}M  (mega donors involved: {br["n_mega"]})')
    for k, v in br['parts'].items():
        print(f'   {k:<42s} {v / 1e6:+8.2f}M')
        log(f'bridge_{a}_{b}_{k.split(" (")[0].replace(" ", "_").replace(":", "").replace("/", "")}', round(v, 2))
n_mega_donors = int((df[SUM] > MEGA_T).any(axis=1).sum())
mega_ever_rev = df.loc[(df[SUM] > MEGA_T).any(axis=1), 'Monetary'].sum()
print(f'\nDonors with any single year > EUR {MEGA_T:,}: {n_mega_donors} = EUR {mega_ever_rev / 1e6:.2f}M '
      f'({mega_ever_rev / total_rev * 100:.1f}% of 5-year revenue)')
log('mega_donors_n', n_mega_donors)
log('mega_donors_rev_share', round(mega_ever_rev / total_rev, 4))

annual = pd.DataFrame({
    'Year': YEARS,
    'Active': [int(df[f'active_{y}'].sum()) for y in YEARS],
    'Revenue': [df[f'SUM{y}'].sum() for y in YEARS],
    'Revenue_ex_mega': [df.loc[df[f'SUM{y}'] <= MEGA_T, f'SUM{y}'].sum() for y in YEARS],
    'Median_gift_active': [df.loc[df[f'active_{y}'] == 1, f'SUM{y}'].median() for y in YEARS],
})
print(annual.round(1).to_string(index=False))
for _, r in annual.iterrows():
    log(f'revenue_{int(r.Year)}', round(r.Revenue, 2))
    log(f'active_{int(r.Year)}', int(r.Active))
    log(f'revenue_ex_mega_{int(r.Year)}', round(r.Revenue_ex_mega, 2))

# ----------------------------------------------------------------------------
# 3b. WHAT DRIVES THE SWINGS?  Donor bands by annual giving level + migration
# ----------------------------------------------------------------------------
BAND_BINS = [-1, 0, 100, 1000, 1e12]
BAND_LAB = ['No gift', 'Up to 100', '100-1,000', 'Over 1,000']
band_rev, band_n = {}, {}
for y in YEARS:
    b = pd.cut(df[f'SUM{y}'], BAND_BINS, labels=BAND_LAB)
    band_rev[y] = df.groupby(b)[f'SUM{y}'].sum()
    band_n[y] = b.value_counts()
band_rev = pd.DataFrame(band_rev).T[BAND_LAB[1:]]
band_n = pd.DataFrame(band_n).T[BAND_LAB[1:]]
print('Donors by annual giving band:\n', band_n.to_string())
print('Revenue (EUR M) by annual giving band:\n', (band_rev / 1e6).round(2).to_string())
for y in YEARS:
    for b in BAND_LAB[1:]:
        log(f'band_n_{y}_{b.replace(" ", "_").replace(",", "")}', int(band_n.loc[y, b]))
        log(f'band_rev_{y}_{b.replace(" ", "_").replace(",", "")}', round(band_rev.loc[y, b], 2))


def migration(y0, y1):
    b0 = pd.cut(df[f'SUM{y0}'], BAND_BINS, labels=BAND_LAB)
    b1 = pd.cut(df[f'SUM{y1}'], BAND_BINS, labels=BAND_LAB)
    ct = pd.crosstab(b0, b1).reindex(index=BAND_LAB[1:], columns=BAND_LAB)
    return ct, ct.div(ct.sum(axis=1), axis=0)


mig_1617_n, mig_1617 = migration(2016, 2017)
mig_1819_n, mig_1819 = migration(2018, 2019)
print('Migration 2016->2017 (row %):\n', (mig_1617 * 100).round(1).to_string())
print('Migration 2018->2019 (row %):\n', (mig_1819 * 100).round(1).to_string())
log('mid_band_stay_2016_2017', round(mig_1617.loc['100-1,000', '100-1,000'], 4))
log('mid_band_fall_to_le100_2016_2017', round(mig_1617.loc['100-1,000', 'Up to 100'], 4))
log('mid_band_to_nogift_2016_2017', round(mig_1617.loc['100-1,000', 'No gift'], 4))
log('mid_band_stay_2018_2019', round(mig_1819.loc['100-1,000', '100-1,000'], 4))
total_gifts = {y: df[f'COUNT{y}'].sum() for y in YEARS}
for y in YEARS:
    log(f'gifts_total_{y}', int(total_gifts[y]))
    log(f'avg_gift_{y}', round(df[f'SUM{y}'].sum() / total_gifts[y], 2))

# ----------------------------------------------------------------------------
# 4. INSIGHT: COHORTS, ACQUISITION QUALITY, RETENTION DRIVERS
# ----------------------------------------------------------------------------
sec('4. COHORTS & RETENTION')
# 4a. cohort retention matrix (cohort = first active year in window; 2015 = "existing base")
cohort = pd.DataFrame(index=YEARS, columns=YEARS, dtype=float)
cohort_n = {}
for c in YEARS:
    sub = df[df['First_Active_Year'] == c]
    cohort_n[c] = len(sub)
    for y in YEARS:
        if y >= c:
            cohort.loc[c, y] = sub[f'active_{y}'].mean()
print((cohort * 100).round(1).to_string())
for c in YEARS[:-1]:
    log(f'cohort_{c}_n', cohort_n[c])
    log(f'cohort_{c}_ret_yr2', round(cohort.loc[c, c + 1], 4))
log('cohort_2019_n', cohort_n[2019])

# 4b. first-time vs returning (uses PenultimatePaymentDate: payment before the window = earlier history)
ft = []
for c in YEARS[1:]:
    sub = df[df['First_Active_Year'] == c]
    known_ret = int((sub['PenultimatePaymentDate'] < '2015-01-01').sum())
    ft.append({'Year': c, 'New_in_window': len(sub), 'Known_returning': known_ret,
               'First_time_upper_bound': len(sub) - known_ret})
ft = pd.DataFrame(ft)
ft['Known_returning_pct'] = ft['Known_returning'] / ft['New_in_window']
print(ft.round(3).to_string(index=False))
for _, r in ft.iterrows():
    log(f'new_{int(r.Year)}', int(r.New_in_window))
    log(f'new_{int(r.Year)}_known_returning', int(r.Known_returning))
    log(f'new_{int(r.Year)}_first_time_upper', int(r.First_time_upper_bound))

# 4c. retention drivers: P(active in t+1 | active in t), pooled over 2015->16 ... 2018->19
rows = []
for t in YEARS[:-1]:
    a = df[df[f'active_{t}'] == 1]
    streak = np.ones(len(a), dtype=int)       # consecutive active years ending in t (observed in window)
    alive = np.ones(len(a), dtype=bool)
    for back in range(1, 4):
        yb = t - back
        if yb < YEARS[0]:
            break
        alive = alive & (a[f'active_{yb}'].values == 1)
        streak = streak + alive.astype(int)
    rows.append(pd.DataFrame({
        't': t, 'retained': a[f'active_{t + 1}'].values,
        'gifts': a[f'COUNT{t}'].clip(upper=6).values,
        'amount': pd.cut(a[f'SUM{t}'], [0, 15, 30, 60, 120, 300, 1e9],
                         labels=['<=15', '16-30', '31-60', '61-120', '121-300', '>300']).values,
        'streak': streak,
        'age': pd.cut(a['Age'], [17, 40, 50, 60, 70, 80, 101],
                      labels=['<=40', '41-50', '51-60', '61-70', '71-80', '81-100']).values,
        'gender': a['Gender'].values, 'region': a['Region'].values,
        'merch': a[MERCH[t]].values,
    }))
pool = pd.concat(rows, ignore_index=True)
log('retention_pooled_overall', round(pool['retained'].mean(), 4))
ret_gifts = pool.groupby('gifts')['retained'].agg(['mean', 'size'])
ret_amount = pool.groupby('amount')['retained'].agg(['mean', 'size'])
ret_streak = pool.groupby('streak')['retained'].agg(['mean', 'size'])
ret_age = pool.groupby('age')['retained'].agg(['mean', 'size'])
ret_gender = pool.groupby('gender')['retained'].agg(['mean', 'size'])
ret_region = pool[pool['region'] != 'Unknown'].groupby('region')['retained'].agg(['mean', 'size'])
ret_merch = pool.groupby('merch')['retained'].agg(['mean', 'size'])
for nm, tb in [('gifts', ret_gifts), ('amount', ret_amount), ('streak', ret_streak), ('age', ret_age),
               ('gender', ret_gender), ('merch', ret_merch)]:
    print(f'\nRetention by {nm} (pooled transitions):')
    print((tb['mean'] * 100).round(1).to_dict())
    for idx, r in tb.iterrows():
        log(f'retention_by_{nm}_{idx}', round(r['mean'], 4))
log('retention_spread_region_min', round(ret_region['mean'].min(), 4))
log('retention_spread_region_max', round(ret_region['mean'].max(), 4))

# 4d. demographics: revenue and value by age band / region / gender (all donors)
df['Age_Band'] = pd.cut(df['Age'], [17, 40, 50, 60, 70, 80, 101],
                        labels=['<=40', '41-50', '51-60', '61-70', '71-80', '81-100'])
df['Revenue_ex_mega'] = df[SUM].clip(upper=MEGA_T).sum(axis=1)  # cap each year at 10k -> robust typical value
age_tab = df.groupby('Age_Band').agg(N=('Monetary', 'size'), Rev=('Monetary', 'sum'),
                                     Median_M=('Monetary', 'median'), Mean_M_capped=('Revenue_ex_mega', 'mean'))
age_tab['Rev_share_known_age'] = age_tab['Rev'] / age_tab['Rev'].sum()
print(age_tab.round(2).to_string())
share_70plus_known = df.loc[df['Age'] >= 70, 'Monetary'].sum() / df.loc[df['Age'].notna(), 'Monetary'].sum()
share_70plus_n = (df['Age'] >= 70).sum() / df['Age'].notna().sum()
print(f'Age>=70: {share_70plus_n * 100:.1f}% of donors with known age, {share_70plus_known * 100:.1f}% of their revenue')
log('age70plus_donor_share_known_age', round(share_70plus_n, 4))
log('age70plus_rev_share_known_age', round(share_70plus_known, 4))
reg_tab = df[df['Region'] != 'Unknown'].groupby('Region').agg(
    N=('Monetary', 'size'), Rev=('Monetary', 'sum'), Median_M=('Monetary', 'median'),
    Mean_M_capped=('Revenue_ex_mega', 'mean'))
print(reg_tab.round(1).to_string())
vienna = reg_tab.loc['Vienna (1xxx)']
log('vienna_n', int(vienna['N']))
log('vienna_mean_value_capped', round(vienna['Mean_M_capped'], 2))
log('other_regions_mean_value_capped', round(
    (reg_tab['Mean_M_capped'].drop('Vienna (1xxx)') * reg_tab['N'].drop('Vienna (1xxx)')).sum() /
    reg_tab['N'].drop('Vienna (1xxx)').sum(), 2))

# 4e. "ask ladder": are gift amounts standardised?  Single-gift donors only, so amounts are individual gifts.
ladder = {}
for y in YEARS:
    sg = df.loc[df[f'COUNT{y}'] == 1, f'SUM{y}']
    ladder[y] = ((sg / 7.5).round(6) % 1 == 0).mean()
print('Share of single-gift donor-years that are multiples of EUR 7.5:', {y: round(v, 3) for y, v in ladder.items()})
single = df.loc[df['COUNT2019'] == 1, 'SUM2019']
top_amounts = single.round(2).value_counts().head(8)
print('Most common single gifts 2019:', top_amounts.to_dict())
asks = (single / 0.75).round(2)
print('Same amounts divided by 0.75:', asks.value_counts().head(8).to_dict())
for y_, v_ in ladder.items():
    log(f'single_gift_multiple_of_7_5_share_{y_}', round(v_, 4))
log('single_gift_2019_top8_amount_share', round(top_amounts.sum() / len(single), 4))
log('single_gift_2019_top8_amounts', '|'.join(str(a) for a in top_amounts.index))

# ----------------------------------------------------------------------------
# 5. REQUIRED METHOD 1: RFM (tie-aware)
# ----------------------------------------------------------------------------
sec('5. RFM')


def score_quintile(series, reverse=False):
    pct = series.rank(method='average', pct=True)          # ties share the same rank -> same score
    labels = [5, 4, 3, 2, 1] if reverse else [1, 2, 3, 4, 5]
    return pd.cut(pct, bins=[0, 0.2, 0.4, 0.6, 0.8, 1.01], labels=labels, include_lowest=True).astype(int)


df['R_Score'] = score_quintile(df['Recency'], reverse=True)
df['F_Score'] = score_quintile(df['Frequency'])
df['M_Score'] = score_quintile(df['Monetary'])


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
    if r <= 2 and f >= 3: return 'At Risk'
    if r >= 3 and f <= 2: return 'Promising'
    return 'Need Attention'


# vectorised through the 125 unique score combinations (fast, identical result)
combo = df[['R_Score', 'F_Score', 'M_Score']].drop_duplicates()
combo['RFM_Segment'] = [rfm_segment(r, f, m) for r, f, m in zip(combo.R_Score, combo.F_Score, combo.M_Score)]
df = df.merge(combo, on=['R_Score', 'F_Score', 'M_Score'], how='left')
assert len(df) == N and df['RFM_Segment'].notna().all()

rfm = df.groupby('RFM_Segment').agg(N=('Customer Number', 'count'), Recency=('Recency', 'mean'),
                                    Frequency=('Frequency', 'mean'), Monetary=('Monetary', 'mean'),
                                    Revenue=('Monetary', 'sum'), Median_M=('Monetary', 'median'))
rfm['Pct_Donors'] = rfm['N'] / N
rfm['Pct_Revenue'] = rfm['Revenue'] / total_rev
rfm = rfm.sort_values('Revenue', ascending=False)
print(rfm.round(3).to_string())
champ_loyal = rfm.loc[['Champions', 'Loyal']]
log('rfm_champions_loyal_donor_share', round(champ_loyal['Pct_Donors'].sum(), 4))
log('rfm_champions_loyal_rev_share', round(champ_loyal['Pct_Revenue'].sum(), 4))
for seg, r in rfm.iterrows():
    log(f'rfm_{seg.replace(" ", "_")}_n', int(r.N))
    log(f'rfm_{seg.replace(" ", "_")}_rev_share', round(r.Pct_Revenue, 4))
rfm.round(4).to_csv('v4_rfm_summary.csv', sep=';', decimal=',')

# ----------------------------------------------------------------------------
# 6. REQUIRED METHOD 2: K-MEANS (log-scaled; no imputed features)
# ----------------------------------------------------------------------------
sec('6. K-MEANS')
# Log transform instead of winsorising: keeps rank information of the heavy tail (mega gifts) without letting
# 100 donors dominate the geometry.  Age is NOT a clustering feature (62% known only) - used to profile instead.
KM_FEATS = ['log_R', 'log_F', 'log_M', 'log_AvgGift', 'Active_Years']
df['log_R'] = np.log1p(df['Recency'])
df['log_F'] = np.log1p(df['Frequency'])
df['log_M'] = np.log1p(df['Monetary'])
df['log_AvgGift'] = np.log1p(df['Avg_Gift'])
Xs = StandardScaler().fit_transform(df[KM_FEATS])

rs = np.random.RandomState(SEED)
sample_idx = rs.choice(N, 40000, replace=False)
kmetrics = []
for k in range(2, 9):
    lab = KMeans(k, n_init=5, random_state=SEED).fit(Xs[sample_idx]).labels_
    kmetrics.append({'k': k, 'silhouette': silhouette_score(Xs[sample_idx], lab),
                     'calinski_harabasz': calinski_harabasz_score(Xs[sample_idx], lab),
                     'davies_bouldin': davies_bouldin_score(Xs[sample_idx], lab)})
kmetrics = pd.DataFrame(kmetrics)
print(kmetrics.round(3).to_string(index=False))
# Analyst choice, documented honestly: silhouette is highest at k=2 (the trivial active/lapsed split) and then stays
# flat around 0.28-0.30 for k=3..8 -> donation behaviour is a continuum, not well separated blobs (typical for
# donor data).  k=5 is chosen because it yields personas that need different actions, and it is reproducible
# (bootstrap ARI below).  The metrics table is reported in the README, not hidden.
K_FINAL = 5
km = KMeans(K_FINAL, n_init=20, random_state=SEED).fit(Xs)
df['KM_raw'] = km.labels_
sil_full_sample = silhouette_score(Xs[sample_idx], km.labels_[sample_idx])
log('kmeans_k', K_FINAL)
log('kmeans_silhouette_k5_sample', round(sil_full_sample, 4))
for _, r in kmetrics.iterrows():
    log(f'kmeans_sil_k{int(r.k)}', round(r.silhouette, 4))

aris = []
for i in range(15):
    idx = rs.choice(N, 30000, replace=False)
    k2 = KMeans(K_FINAL, n_init=10, random_state=100 + i).fit(Xs[idx])
    aris.append(adjusted_rand_score(km.labels_[idx], k2.labels_))
print(f'Bootstrap stability ARI: {np.mean(aris):.3f} +/- {np.std(aris):.3f}')
log('kmeans_bootstrap_ari_mean', round(np.mean(aris), 4))
log('kmeans_bootstrap_ari_std', round(np.std(aris), 4))

prof = df.groupby('KM_raw').agg(N=('Customer Number', 'count'), Recency=('Recency', 'median'),
                                Frequency=('Frequency', 'median'), Monetary=('Monetary', 'median'),
                                Avg_Gift=('Avg_Gift', 'median'), Active_Years=('Active_Years', 'mean'),
                                Revenue=('Monetary', 'sum'), Age=('Age', 'mean'), Merch=('Merch_Buyer', 'mean'),
                                Active_2019=('active_2019', 'mean'))
print(prof.round(2).to_string())

# Name clusters from their measured profile (rule-based, so a different cluster order cannot mislabel them)
names = {}
left = set(prof.index)
core = prof.loc[list(left), 'Active_Years'].idxmax(); names[core] = 'Loyal Core'; left.discard(core)
one_time = prof.loc[list(left), 'Active_2019'].idxmin(); names[one_time] = 'One-Time Small Givers (lapsed)'; left.discard(one_time)
starters = prof.loc[list(left), 'Active_2019'].idxmax(); names[starters] = 'Recent Starters'; left.discard(starters)
bigger = prof.loc[list(left), 'Avg_Gift'].idxmax(); names[bigger] = 'Lapsed Larger Givers'; left.discard(bigger)
fading = left.pop(); names[fading] = 'Fading Regulars'
assert len(set(names.values())) == K_FINAL
df['KMeans_Persona'] = df['KM_raw'].map(names)
KM_ORDER = ['Loyal Core', 'Recent Starters', 'Fading Regulars', 'Lapsed Larger Givers', 'One-Time Small Givers (lapsed)']
KM_COL = {'Loyal Core': C['green'], 'Recent Starters': C['teal'], 'Fading Regulars': C['orange'],
          'Lapsed Larger Givers': C['red'], 'One-Time Small Givers (lapsed)': C['light']}

kmp = df.groupby('KMeans_Persona').agg(
    N=('Customer Number', 'count'), Recency_med=('Recency', 'median'), Frequency_med=('Frequency', 'median'),
    Monetary_med=('Monetary', 'median'), Monetary_mean=('Monetary', 'mean'), AvgGift_med=('Avg_Gift', 'median'),
    Active_Years=('Active_Years', 'mean'), Revenue=('Monetary', 'sum'), Age=('Age', 'mean'),
    Merch=('Merch_Buyer', 'mean'), Active_2019=('active_2019', 'mean')).reindex(KM_ORDER)
kmp['Pct_Donors'] = kmp['N'] / N
kmp['Pct_Revenue'] = kmp['Revenue'] / total_rev
print('\nK-Means personas:\n', kmp.round(3).to_string())
for nm, r in kmp.iterrows():
    key = nm.split(' (')[0].replace(' ', '_')
    log(f'km_{key}_n', int(r.N))
    log(f'km_{key}_donor_share', round(r.Pct_Donors, 4))
    log(f'km_{key}_rev_share', round(r.Pct_Revenue, 4))
    log(f'km_{key}_active2019', round(r.Active_2019, 4))
kmp.round(4).to_csv('v4_kmeans_summary.csv', sep=';', decimal=',')

# --- cross-method agreement RFM vs K-Means ---------------------------------
ari_rk = adjusted_rand_score(df['RFM_Segment'], df['KMeans_Persona'])
nmi_rk = normalized_mutual_info_score(df['RFM_Segment'], df['KMeans_Persona'])
print(f'RFM vs K-Means agreement: ARI={ari_rk:.3f}  NMI={nmi_rk:.3f}')
log('rfm_vs_kmeans_ari', round(ari_rk, 4))
log('rfm_vs_kmeans_nmi', round(nmi_rk, 4))
xt = pd.crosstab(df['RFM_Segment'], df['KMeans_Persona'], normalize='index').reindex(columns=KM_ORDER)

# --- sensitivity: how much does the 2015-count correction change RFM? -------
F_raw = df[['COUNT2015_raw'] + COUNT[1:]].sum(axis=1)
F_raw_score = score_quintile(F_raw)
seg_map = {(r, f, m): rfm_segment(r, f, m) for r in range(1, 6) for f in range(1, 6) for m in range(1, 6)}
seg_raw = pd.Series(list(zip(df['R_Score'], F_raw_score, df['M_Score']))).map(seg_map).values
chg = (seg_raw != df['RFM_Segment'].values).mean()
ari_sens = adjusted_rand_score(seg_raw, df['RFM_Segment'])
print(f'Sensitivity (raw vs halved 2015 count): {chg * 100:.1f}% of donors change RFM segment, ARI={ari_sens:.3f}')
log('sensitivity_2015_count_rfm_changed_share', round(chg, 4))
log('sensitivity_2015_count_rfm_ari', round(ari_sens, 4))

# ----------------------------------------------------------------------------
# 7. VALUE x LIFECYCLE MATRIX (mutually exclusive, no rule-override ordering)
# ----------------------------------------------------------------------------
sec('7. VALUE x LIFECYCLE MATRIX')
VALUE_BINS = [-1, 99.999, 499.999, 2499.999, 1e12]
VALUE_LAB = ['Low (<100)', 'Mid (100-499)', 'High (500-2,499)', 'Major (2,500+)']
df['Value_Tier'] = pd.cut(df['Monetary'], VALUE_BINS, labels=VALUE_LAB)
LIFE_LAB = ['New 2019', 'Active', 'At risk (last gift 2018)', 'Lapsed (2016-17)', 'Long-lapsed (2015)']


def lifecycle(row_active19, row_gave2020, first, last):
    if row_active19 or row_gave2020:
        return 'New 2019' if first == 2019 else 'Active'
    if last == 2018:
        return 'At risk (last gift 2018)'
    if last in (2016, 2017):
        return 'Lapsed (2016-17)'
    return 'Long-lapsed (2015)'


lc_key = df[['active_2019', 'Gave_2020', 'First_Active_Year', 'Last_Active_Year']].drop_duplicates()
lc_key['Lifecycle'] = [lifecycle(a, g, f, l) for a, g, f, l in zip(lc_key.active_2019, lc_key.Gave_2020,
                                                                    lc_key.First_Active_Year, lc_key.Last_Active_Year)]
df = df.merge(lc_key, on=['active_2019', 'Gave_2020', 'First_Active_Year', 'Last_Active_Year'], how='left')
assert len(df) == N and df['Lifecycle'].notna().all() and df['Value_Tier'].notna().all()

vl_n = pd.crosstab(df['Value_Tier'], df['Lifecycle']).reindex(index=VALUE_LAB, columns=LIFE_LAB)
vl_rev = df.pivot_table(index='Value_Tier', columns='Lifecycle', values='Monetary', aggfunc='sum').reindex(index=VALUE_LAB, columns=LIFE_LAB)
print('Donors:\n', vl_n.to_string())
print('Historical revenue (EUR M):\n', (vl_rev / 1e6).round(2).to_string())
assert vl_n.values.sum() == N and abs(vl_rev.values.sum() - total_rev) < 1e-3
life_n = df['Lifecycle'].value_counts()
for l in LIFE_LAB:
    log(f'lifecycle_{l.split(" (")[0].replace(" ", "_")}_n', int(life_n[l]))
lapsed_cells = ['At risk (last gift 2018)', 'Lapsed (2016-17)', 'Long-lapsed (2015)']
big = ['High (500-2,499)', 'Major (2,500+)']
lapsed_big = df[df['Value_Tier'].isin(big) & df['Lifecycle'].isin(lapsed_cells)]
atrisk_big = df[df['Value_Tier'].isin(big) & (df['Lifecycle'] == 'At risk (last gift 2018)')]
lapsed_mid = df[(df['Value_Tier'] == 'Mid (100-499)') & df['Lifecycle'].isin(lapsed_cells)]
print(f'High+Major tiers not currently active: {len(lapsed_big):,} donors, EUR {lapsed_big["Monetary"].sum() / 1e6:.2f}M historical')
print(f'   thereof at risk (last gift 2018): {len(atrisk_big):,}, EUR {atrisk_big["Monetary"].sum() / 1e6:.2f}M')
log('highmajor_notactive_n', len(lapsed_big))
log('highmajor_notactive_rev', round(lapsed_big['Monetary'].sum(), 2))
log('highmajor_atrisk_n', len(atrisk_big))
log('highmajor_atrisk_rev', round(atrisk_big['Monetary'].sum(), 2))
log('mid_notactive_n', len(lapsed_mid))
log('mid_notactive_rev', round(lapsed_mid['Monetary'].sum(), 2))
log('major_tier_n', int((df['Value_Tier'] == 'Major (2,500+)').sum()))
log('major_tier_rev_share', round(df.loc[df['Value_Tier'] == 'Major (2,500+)', 'Monetary'].sum() / total_rev, 4))
log('high_tier_n', int((df['Value_Tier'] == 'High (500-2,499)').sum()))
log('high_tier_rev_share', round(df.loc[df['Value_Tier'] == 'High (500-2,499)', 'Monetary'].sum() / total_rev, 4))
log('mid_tier_rev_share', round(df.loc[df['Value_Tier'] == 'Mid (100-499)', 'Monetary'].sum() / total_rev, 4))
log('low_tier_rev_share', round(df.loc[df['Value_Tier'] == 'Low (<100)', 'Monetary'].sum() / total_rev, 4))
log('low_tier_n', int((df['Value_Tier'] == 'Low (<100)').sum()))

# ----------------------------------------------------------------------------
# 8. PROPENSITY MODEL (out-of-time validation) -> expected value + priority lists
# ----------------------------------------------------------------------------
sec('8. PROPENSITY MODEL')
# Target: "will the donor give in year t?"  Features use ONLY the three years before t (lags 1-3) plus static
# attributes.  LastPaymentDate / PenultimatePaymentDate are NOT used (they would leak the future).
# Train on t=2018 (features 2015-17); test on t=2019 (features 2016-18)  -> genuine out-of-time test.
# Final model is trained on t=2018+2019 and scores t=2020 (features 2017-19).
# Sanity check on real 2020 data: payments dated Jan-Feb 2020 are an independent observed outcome.
GENDER_CODE = {'female': 0, 'male': 1, 'family': 2}
TYPICAL_CAP = 1000.0


def build(t):
    lags = [t - 1, t - 2, t - 3]
    X = pd.DataFrame(index=df.index)
    for i, y in enumerate(lags, start=1):
        X[f'count_l{i}'] = df[f'COUNT{y}'].values
        X[f'logsum_l{i}'] = np.log1p(df[f'SUM{y}'].values)
        X[f'active_l{i}'] = df[f'active_{y}'].values
        X[f'merch_l{i}'] = df[MERCH[y]].values
    X['years_active_win'] = X[['active_l1', 'active_l2', 'active_l3']].sum(axis=1)
    X['count_total'] = X[['count_l1', 'count_l2', 'count_l3']].sum(axis=1)
    X['logsum_total'] = np.log1p(sum(df[f'SUM{y}'] for y in lags).values)
    X['avg_gift'] = np.where(X['count_total'] > 0, sum(df[f'SUM{y}'] for y in lags).values / X['count_total'].replace(0, 1), 0)
    X['streak'] = X['active_l1'] * (1 + X['active_l2'] * (1 + X['active_l3']))
    X['gender'] = df['Gender'].map(GENDER_CODE).fillna(-1).astype(int).astype('category')
    X['region'] = pd.to_numeric(df['Region_Digit'], errors='coerce').fillna(0).astype(int).astype('category')
    X['age'] = df['Age'] - (2020 - t)                  # age at end of year t-1
    typical = pd.concat([df[f'SUM{y}'].where(df[f'SUM{y}'] > 0) for y in lags], axis=1).mean(axis=1).clip(upper=TYPICAL_CAP)
    pop = (X['count_total'] > 0).values                # donors with >=1 gift in the three lag years
    return X, typical, pop


def fit_model(X, y):
    return HistGradientBoostingClassifier(max_iter=250, learning_rate=0.08, max_depth=6, min_samples_leaf=100,
                                          l2_regularization=1.0, categorical_features='from_dtype',
                                          early_stopping=True, validation_fraction=0.1, n_iter_no_change=15,
                                          random_state=SEED)


X18, typ18, pop18 = build(2018)
X19, typ19, pop19 = build(2019)
y18 = df['active_2018'].values
y19 = df['active_2019'].values
mdl = fit_model(X18, y18).fit(X18[pop18], y18[pop18])
p19 = mdl.predict_proba(X19[pop19])[:, 1]
yt = y19[pop19]
auc_model = roc_auc_score(yt, p19)
base19 = (X19.loc[pop19, 'active_l1'] * 100 + X19.loc[pop19, 'count_total']).values        # simple heuristic baseline
auc_base = roc_auc_score(yt, base19)
print(f'Out-of-time test t=2019: n={pop19.sum():,}, base rate={yt.mean():.3f}, AUC model={auc_model:.3f}, AUC heuristic baseline={auc_base:.3f}')
log('model_train_n_2018', int(pop18.sum()))
log('model_test_n_2019', int(pop19.sum()))
log('model_test_base_rate', round(yt.mean(), 4))
log('model_auc_oot_2019', round(auc_model, 4))
log('model_auc_baseline_2019', round(auc_base, 4))

dec = pd.DataFrame({'p': p19, 'y': yt})
dec['decile'] = pd.qcut(dec['p'].rank(method='first'), 10, labels=range(1, 11)).astype(int)
dec_tab = dec.groupby('decile').agg(pred=('p', 'mean'), actual=('y', 'mean'), n=('y', 'size')).sort_index(ascending=False)
dec_tab['lift'] = dec_tab['actual'] / yt.mean()
print(dec_tab.round(3).to_string())
log('model_top_decile_actual_rate', round(dec_tab['actual'].iloc[0], 4))
log('model_bottom_decile_actual_rate', round(dec_tab['actual'].iloc[-1], 4))
log('model_top_decile_lift', round(dec_tab['lift'].iloc[0], 3))
cal_err = abs(p19.mean() - yt.mean())
log('model_calibration_mean_pred_minus_actual', round(p19.mean() - yt.mean(), 4))

# gains for who-will-give and for realised (capped) revenue
rev19 = df.loc[pop19, 'SUM2019'].clip(upper=TYPICAL_CAP).values
ev19 = p19 * typ19[pop19].fillna(typ19[pop19].median()).values
order_m = np.argsort(-ev19)
order_b = np.argsort(-base19, kind='stable')
rs2 = np.random.RandomState(SEED)
cut = np.arange(1, 101)
n_pop = len(yt)


def gains(order, target):
    cs = np.cumsum(target[order]) / target.sum()
    return np.array([cs[int(n_pop * c / 100) - 1] for c in cut])


g_people_m = gains(np.argsort(-p19), yt.astype(float))
g_people_b = gains(order_b, yt.astype(float))
g_rev_m = gains(order_m, rev19)
g_rev_b = gains(order_b, rev19)
for q in (10, 20, 30):
    print(f'Top {q}% by model: {g_people_m[q - 1] * 100:.1f}% of 2019 givers, {g_rev_m[q - 1] * 100:.1f}% of capped 2019 revenue  '
          f'| baseline: {g_people_b[q - 1] * 100:.1f}% / {g_rev_b[q - 1] * 100:.1f}%')
log('gain_top20_people_model', round(g_people_m[19], 4))
log('gain_top20_people_baseline', round(g_people_b[19], 4))
log('gain_top20_rev_model', round(g_rev_m[19], 4))
log('gain_top20_rev_baseline', round(g_rev_b[19], 4))
log('gain_top50_rev_model', round(g_rev_m[49], 4))

# permutation importance on a held-out sample (test year)
pi_idx = rs2.choice(np.where(pop19)[0], 25000, replace=False)
Xpi = X19.iloc[pi_idx]
pi = permutation_importance(mdl, Xpi, y19[pi_idx], scoring='roc_auc', n_repeats=3, random_state=SEED, n_jobs=1)
imp = pd.Series(pi.importances_mean, index=Xpi.columns).sort_values(ascending=False)
print('Top drivers (AUC drop when permuted):', imp.head(8).round(4).to_dict())
for k_, v_ in imp.head(6).items():
    log(f'importance_{k_}', round(v_, 4))

# value-at-risk validation: among donors who gave in 2018, does ranking by typical*(1-p) find the real losses?
pool18 = (X19['active_l1'].values == 1)
Xr = X19[pool18]
pr = mdl.predict_proba(Xr)[:, 1]
tr = typ19[pool18].fillna(0).values
var_score = tr * (1 - pr)
lost_real = ((y19[pool18] == 0) * tr)                  # typical value of donors who really lapsed in 2019
o = np.argsort(-var_score)
cs = np.cumsum(lost_real[o]) / lost_real.sum()
k20 = int(len(o) * 0.2)
cs_p = np.cumsum(lost_real[np.argsort(-tr)]) / lost_real.sum()      # baseline: rank by value only
print(f'Value-at-risk ranking: top 20% of last-year donors capture {cs[k20 - 1] * 100:.1f}% of lapsed typical value '
      f'(value-only ranking: {cs_p[k20 - 1] * 100:.1f}%, random 20%)')
log('var_top20_capture_model', round(cs[k20 - 1], 4))
log('var_top20_capture_value_only', round(cs_p[k20 - 1], 4))

# --- final model -> scores for 2020 ----------------------------------------
Xf = pd.concat([X18[pop18], X19[pop19]])
yf = np.concatenate([y18[pop18], y19[pop19]])
mdl_f = fit_model(Xf, yf).fit(Xf, yf)
X20, typ20, pop20 = build(2020)
p20 = np.full(N, np.nan)
p20[pop20] = mdl_f.predict_proba(X20[pop20])[:, 1]
df['P_Gift_2020'] = p20
df['Typical_Gift'] = typ20.values
df['Expected_Value_2020'] = df['P_Gift_2020'] * df['Typical_Gift']
print(f'Scored for 2020: {pop20.sum():,} donors with >=1 gift in 2017-2019; not scored (last gift before 2017): {(~pop20).sum():,}')
log('scored_2020_n', int(pop20.sum()))
log('not_scored_2020_n', int((~pop20).sum()))

# external sanity check with REAL early-2020 payments (Jan 1 - Feb 13, ~6 weeks)
obs = df.loc[pop20, 'Gave_2020'].values
auc20 = roc_auc_score(obs, p20[pop20])
print(f'Check vs observed Jan-Feb 2020 payments: n={pop20.sum():,}, observed rate={obs.mean():.3f}, AUC={auc20:.3f}')
log('model_auc_vs_early_2020_observed', round(auc20, 4))
log('early_2020_observed_rate_scored', round(obs.mean(), 4))
dq = pd.DataFrame({'p': p20[pop20], 'obs': obs})
dq['q'] = pd.qcut(dq['p'].rank(method='first'), 5, labels=['Q1 (lowest)', 'Q2', 'Q3', 'Q4', 'Q5 (highest)'])
q_tab = dq.groupby('q', observed=True).agg(pred=('p', 'mean'), observed_early2020=('obs', 'mean'))
print(q_tab.round(4).to_string())
log('early2020_rate_top_quintile', round(q_tab['observed_early2020'].iloc[-1], 4))
log('early2020_rate_bottom_quintile', round(q_tab['observed_early2020'].iloc[0], 4))

# --- priority lists (heuristic prioritisation, NOT a causal uplift model) ---
df['Value_At_Risk'] = df['Typical_Gift'].fillna(0) * (1 - df['P_Gift_2020'])
ret_pool = df[(df['active_2019'] == 1) & (df['Gave_2020'] == 0) & df['P_Gift_2020'].notna()]
ret_list = ret_pool.sort_values('Value_At_Risk', ascending=False).head(5000)
win_pool = df[(df['active_2019'] == 0) & (df['Gave_2020'] == 0) & df['P_Gift_2020'].notna()]
win_list = win_pool.sort_values('Expected_Value_2020', ascending=False).head(5000)
cols = ['Customer Number', 'Value_Tier', 'Lifecycle', 'RFM_Segment', 'KMeans_Persona', 'Monetary', 'Typical_Gift',
        'P_Gift_2020', 'Expected_Value_2020', 'Value_At_Risk']
ret_list[cols].round(4).to_csv('v4_priority_retention_top5000.csv', sep=';', decimal=',', index=False)
win_list[cols].round(4).to_csv('v4_priority_winback_top5000.csv', sep=';', decimal=',', index=False)
print(f'Retention pool (gave 2019, no 2020 payment yet): {len(ret_pool):,}; win-back pool (not active 2019, scored): {len(win_pool):,}')
print('Retention top-5000: mean P =', round(ret_list['P_Gift_2020'].mean(), 3), ' mean typical gift =', round(ret_list['Typical_Gift'].mean(), 1))
print('Win-back  top-5000: mean P =', round(win_list['P_Gift_2020'].mean(), 3), ' mean typical gift =', round(win_list['Typical_Gift'].mean(), 1))
log('retention_pool_n', len(ret_pool))
log('winback_pool_n', len(win_pool))
log('retention_top5000_mean_p', round(ret_list['P_Gift_2020'].mean(), 4))
log('retention_top5000_mean_typical', round(ret_list['Typical_Gift'].mean(), 2))
log('winback_top5000_mean_p', round(win_list['P_Gift_2020'].mean(), 4))
log('winback_top5000_mean_typical', round(win_list['Typical_Gift'].mean(), 2))
log('retention_top5000_value_at_risk_sum', round(ret_list['Value_At_Risk'].sum(), 2))
log('winback_top5000_expected_value_sum', round(win_list['Expected_Value_2020'].sum(), 2))

# ----------------------------------------------------------------------------
# 9. VISUALISATIONS
# ----------------------------------------------------------------------------
sec('9. VISUALISATIONS')
SEG_COL = {'Champions': '#1a9850', 'Loyal': '#66bd63', 'Potential Loyalist': '#a6d96a', 'New Donors': '#d9ef8b',
           'Promising': '#fee08b', 'Need Attention': '#fdae61', 'About to Sleep': '#f46d43',
           'At Risk': '#d73027', 'Cannot Lose Them': '#7f0000', 'Hibernating': '#9e9e9e'}
BAND_COL = {'Up to 100': C['teal'], '100-1,000': C['orange'], 'Over 1,000': C['red']}


def fm(v, d=1):
    return f'EUR {v / 1e6:.{d}f}M'


# --- 01 concentration ---------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
ax = axes[0]
xs = np.linspace(0, 1, len(asc))
step = max(1, len(asc) // 2000)
lor = np.concatenate([[0], cum_asc / cum_asc[-1]])
xl = np.concatenate([[0], np.arange(1, N + 1) / N])
sel = np.unique(np.append(np.arange(0, len(xl), step), len(xl) - 1))   # always include the final point (1, 1)
xl, lor = xl[sel], lor[sel]
ax.fill_between(xl, xl, lor, color=C['blue'], alpha=0.15, label=f'Inequality area (Gini {gini:.2f})')
ax.plot(xl, lor, color=C['blue'], lw=2.5, label='Cumulative revenue share')
ax.plot([0, 1], [0, 1], color=C['gray'], ls='--', lw=1, label='Perfect equality')
ax.set_xlabel('Donors, ordered from smallest to largest 5-year total (cumulative share)')
ax.set_ylabel('Cumulative share of 5-year revenue')
ax.set_title('Lorenz curve: a small group carries the revenue')
ax.legend(loc='upper left', fontsize=9)
ax.annotate(f'Bottom 50% of donors\n= {bottom50_share * 100:.0f}% of revenue', xy=(0.5, lor[np.searchsorted(xl, 0.5)]), xytext=(0.12, 0.33),
            arrowprops=dict(arrowstyle='->', color=C['dark']), fontsize=10)
ax = axes[1]
labs = ['Top 0.1%', 'Top 1%', 'Top 5%', 'Top 20%']
vals = [top_share[p] * 100 for p in [0.001, 0.01, 0.05, 0.20]]
counts = [int(N * p) for p in [0.001, 0.01, 0.05, 0.20]]
bars = ax.bar([f'{l}\n({c_:,} donors)' for l, c_ in zip(labs, counts)], vals, color=[C['red'], C['orange'], C['blue'], C['teal']], width=0.6)
for b_, v_, c_ in zip(bars, vals, counts):
    ax.text(b_.get_x() + b_.get_width() / 2, v_ + 1.2, f'{v_:.0f}%', ha='center', fontsize=14, fontweight='bold')
ax.set_ylim(0, 90)
ax.set_ylabel('Share of 5-year revenue (%)')
ax.set_title('Share of 2015-2019 revenue by donor group')
fig.suptitle(f'Revenue concentration: top 5% of donors = {top_share[0.05] * 100:.0f}% of revenue', y=1.02)
save(fig, 'v4_01_concentration.png')


# --- 02 revenue rollercoaster ------------------------------------------------
def waterfall(ax, br, title):
    names_ = ['Lost\ndonors', 'Retained:\ngave less', 'Retained:\ngave more', 'New /\nreturning', f'Mega donors\n(>{MEGA_T // 1000}k)']
    vals_ = list(br['parts'].values())
    labels_ = [f'{br["y0"]}\nrevenue'] + names_ + [f'{br["y1"]}\nrevenue']
    cum = br['rev0']
    ax.bar(0, br['rev0'] / 1e6, color=C['dark'])
    ax.text(0, br['rev0'] / 1e6 + 0.3, f'{br["rev0"] / 1e6:.1f}M', ha='center', fontsize=10, fontweight='bold')
    for i, v_ in enumerate(vals_, start=1):
        bottom = cum if v_ >= 0 else cum + v_
        ax.bar(i, abs(v_) / 1e6, bottom=bottom / 1e6, color=C['green'] if v_ >= 0 else C['red'])
        ax.text(i, (max(cum, cum + v_)) / 1e6 + 0.3, f'{v_ / 1e6:+.1f}M', ha='center', fontsize=10, fontweight='bold')
        cum += v_
    ax.bar(len(vals_) + 1, br['rev1'] / 1e6, color=C['dark'])
    ax.text(len(vals_) + 1, br['rev1'] / 1e6 + 0.3, f'{br["rev1"] / 1e6:.1f}M', ha='center', fontsize=10, fontweight='bold')
    ax.set_xticks(range(len(labels_)))
    ax.set_xticklabels(labels_, fontsize=8.5)
    ax.set_ylabel('EUR million')
    ax.set_title(title)
    ax.set_ylim(0, max(br['rev0'], br['rev1']) / 1e6 * 1.18)


fig, axes = plt.subplots(2, 2, figsize=(17, 11))
ax = axes[0, 0]
bottom = np.zeros(len(YEARS))
for b_ in BAND_LAB[1:]:
    ax.bar([str(y) for y in YEARS], band_rev[b_].values / 1e6, bottom=bottom, color=BAND_COL[b_],
           label=f'Donors giving {b_} that year')
    bottom += band_rev[b_].values / 1e6
for i, y in enumerate(YEARS):
    ax.text(i, bottom[i] + 0.3, f'{bottom[i]:.1f}M', ha='center', fontweight='bold')
ax.set_ylabel('EUR million')
ax.set_title('Annual revenue by the donor\'s giving level that year')
ax.legend(fontsize=8.5, loc='upper right')
ax.set_ylim(0, 25)

ax = axes[0, 1]
for b_ in BAND_LAB[1:]:
    idx = band_n[b_] / band_n[b_].iloc[0] * 100
    ax.plot(YEARS, idx.values, 'o-', lw=2.5, color=BAND_COL[b_], label=f'{b_} (2015: {band_n[b_].iloc[0]:,} donors)')
    ax.text(2019.05, idx.values[-1], f'{idx.values[-1]:.0f}', va='center', fontsize=9, color=BAND_COL[b_])
ax.axhline(100, color=C['gray'], ls=':', lw=1)
ax.set_xticks(YEARS)
ax.set_ylabel('Number of donors, 2015 = 100')
ax.set_title('Who swings? The 100-1,000 band moves, the small-gift base is steadier')
ax.legend(fontsize=8.5)

waterfall(axes[1, 0], bridges[(2016, 2017)], '2016 -> 2017: where did the EUR 10.6M go?')
waterfall(axes[1, 1], bridges[(2018, 2019)], '2018 -> 2019: where did the EUR 10.5M come from?')
fig.suptitle('The revenue rollercoaster is a mid-level-donor story, not only a mega-gift story', y=1.0)
fig.tight_layout()
save(fig, 'v4_02_revenue_rollercoaster.png')

# --- 03 band migration -------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
for ax, mig, mign, ttl in [(axes[0], mig_1617, mig_1617_n, '2016 -> 2017 (collapse)'),
                           (axes[1], mig_1819, mig_1819_n, '2018 -> 2019 (rebound)')]:
    annot = np.array([[f'{mig.iloc[i, j] * 100:.0f}%\n({mign.iloc[i, j]:,})' for j in range(4)] for i in range(3)])
    sns.heatmap(mig * 100, annot=annot, fmt='', cmap='Blues', cbar=False, ax=ax, vmin=0, vmax=80,
                linewidths=1, linecolor='white', annot_kws={'fontsize': 10})
    ax.set_xlabel('Giving level in the following year')
    ax.set_ylabel('Giving level in the starting year')
    ax.set_title(f'Where do donors go next?  {ttl}')
    ax.grid(False)
fig.suptitle('Donor migration between giving levels (row % of donors; number of donors in brackets)', y=1.03)
fig.tight_layout()
save(fig, 'v4_03_band_migration.png')

# --- 04 cohorts + acquisition quality ---------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(16, 5.8))
ax = axes[0]
annot = (cohort * 100).round(0).map(lambda v: '' if pd.isna(v) else f'{v:.0f}%')
sns.heatmap(cohort * 100, annot=annot, fmt='', cmap='YlGnBu', vmin=20, vmax=100, ax=ax, cbar_kws={'label': '% still giving'},
            linewidths=1, linecolor='white')
ax.set_yticklabels([f'{c}  (n={cohort_n[c]:,})' for c in YEARS], rotation=0)
ax.set_xlabel('Calendar year')
ax.set_ylabel('Cohort = first year with a gift in the data')
ax.set_title('Cohort retention: the cliff is year 2, then it flattens')
ax.grid(False)
ax = axes[1]
w = 0.6
yrs = ft['Year'].values
ax.bar(yrs, ft['First_time_upper_bound'], width=w, color=C['green'], label='Not known to have given before 2015\n(upper bound for truly first-time)')
ax.bar(yrs, ft['Known_returning'], width=w, bottom=ft['First_time_upper_bound'], color=C['orange'],
       label='Known returning donors\n(earlier payment before 2015)')
for _, r in ft.iterrows():
    ax.text(r.Year, r.New_in_window + 1500, f'{r.New_in_window / 1000:.0f}k', ha='center', fontweight='bold')
    ax.text(r.Year, r.First_time_upper_bound / 2, f'{r.First_time_upper_bound / 1000:.0f}k', ha='center', color='white', fontweight='bold')
    ax.text(r.Year, r.First_time_upper_bound + r.Known_returning / 2, f'{r.Known_returning_pct * 100:.0f}%', ha='center', fontsize=9)
ax.set_xticks(yrs)
ax.set_ylabel('Donors whose first gift in the data falls in this year')
ax.set_title('"New" donors are a mix: first-time vs returning')
ax.legend(fontsize=8.5, loc='upper right')
ax.set_ylim(0, 90000)
fig.suptitle('Acquisition & retention: the base leaks after the first year, and "new" is not always new', y=1.02)
fig.tight_layout()
save(fig, 'v4_04_cohorts_acquisition.png')

# --- 05 retention drivers ----------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(17, 9.5))
overall = pool['retained'].mean() * 100


def rbar(ax, tb, title, xlabel, color, rot=0, fmt_idx=lambda i: str(i)):
    v = tb['mean'].values * 100
    bars_ = ax.bar([fmt_idx(i) for i in tb.index], v, color=color)
    for b_, v_, n_ in zip(bars_, v, tb['size'].values):
        ax.text(b_.get_x() + b_.get_width() / 2, v_ + 1, f'{v_:.0f}%', ha='center', fontsize=10, fontweight='bold')
    ax.axhline(overall, color=C['dark'], ls='--', lw=1)
    ax.text(ax.get_xlim()[1], overall + 1, f'all donors {overall:.0f}%', ha='right', fontsize=8, color=C['dark'])
    ax.set_ylim(0, 105)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel('% giving again next year')
    ax.tick_params(axis='x', rotation=rot)


rbar(axes[0, 0], ret_gifts, 'More gifts in a year -> much higher retention', 'Number of gifts in the year (6 = 6+)', C['blue'],
     fmt_idx=lambda i: f'{int(i)}')
rbar(axes[0, 1], ret_streak, 'Consecutive years of giving', 'Years in a row (observed, max 4)', C['teal'], fmt_idx=lambda i: f'{int(i)}')
rbar(axes[0, 2], ret_amount, 'Gift amount in the year', 'Total given that year (EUR)', C['orange'])
rbar(axes[1, 0], ret_age, 'Age', 'Age band (donors with known age)', C['purple'])
tb = pd.concat([ret_gender.rename(index={'family': 'Family', 'female': 'Female', 'male': 'Male'}),
                ret_merch.rename(index={0: 'No merch', 1: 'Merch buyer'})])
rbar(axes[1, 1], tb, 'Gender and merchandise buyers', '', C['gray'])
tb = ret_region.sort_values('mean')
ax = axes[1, 2]
ax.barh([i.split(' (')[0] for i in tb.index], tb['mean'] * 100, color=C['dark'], alpha=0.8)
for i, v in enumerate(tb['mean'].values * 100):
    ax.text(v + 0.5, i, f'{v:.0f}%', va='center', fontsize=9)
ax.axvline(overall, color=C['dark'], ls='--', lw=1)
ax.set_xlim(0, 100)
ax.set_title('Region (retention barely differs)')
ax.set_xlabel('% giving again next year')
fig.suptitle(f'What predicts that a donor gives again?  (pooled over 4 year-to-year transitions, n={len(pool):,} donor-years)', y=1.0)
fig.tight_layout()
save(fig, 'v4_05_retention_drivers.png')


# --- 06 RFM cube (3D) --------------------------------------------------------
cube = df.groupby(['R_Score', 'F_Score', 'M_Score']).agg(N=('Monetary', 'size'), Rev=('Monetary', 'sum')).reset_index()
cube['Seg'] = [seg_map[(r, f, m)] for r, f, m in zip(cube.R_Score, cube.F_Score, cube.M_Score)]
fig = plt.figure(figsize=(18, 8.5))
for i, (el, az) in enumerate([(22, -58), (18, 38)]):
    ax = fig.add_subplot(1, 2, i + 1, projection='3d')
    for seg, g in cube.groupby('Seg'):
        ax.scatter(g.R_Score, g.F_Score, g.M_Score, s=25 + 1500 * np.sqrt(g.N / cube.N.max()), c=SEG_COL[seg],
                   alpha=0.78, edgecolors='k', linewidths=0.4, depthshade=True)
    ax.set_xlabel('Recency score\n(5 = gave recently)', labelpad=8)
    ax.set_ylabel('Frequency score\n(5 = many gifts)', labelpad=8)
    ax.set_zlabel('Monetary score\n(5 = high total)', labelpad=8)
    for setter in (ax.set_xticks, ax.set_yticks, ax.set_zticks):
        setter([1, 2, 3, 4, 5])
    ax.set_xlim(0.5, 5.5); ax.set_ylim(0.5, 5.5); ax.set_zlim(0.5, 5.5)
    ax.view_init(elev=el, azim=az)
handles = [Line2D([0], [0], marker='o', color='w', markerfacecolor=SEG_COL[s], markeredgecolor='k', markersize=11,
                  label=f'{s}  ({rfm.loc[s, "Pct_Donors"] * 100:.0f}% donors, {rfm.loc[s, "Pct_Revenue"] * 100:.0f}% revenue)')
           for s in rfm.index]
fig.legend(handles=handles, loc='lower center', ncol=5, fontsize=9.5, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.suptitle('The RFM cube: 125 score cells, bubble size = number of donors, colour = RFM segment', y=0.96)
save(fig, 'v4_06_rfm_cube_3d.png')

# --- 07 K-Means space (3D) ---------------------------------------------------
view = df.sample(12000, random_state=SEED)
fig = plt.figure(figsize=(18, 8.5))
for i, (el, az) in enumerate([(20, -62), (14, 35)]):
    ax = fig.add_subplot(1, 2, i + 1, projection='3d')
    for nm in KM_ORDER:
        g = view[view['KMeans_Persona'] == nm]
        ax.scatter(g['log_R'], g['log_F'], g['log_M'], s=5, c=KM_COL[nm], alpha=0.35, depthshade=True)
        cen = df.loc[df['KMeans_Persona'] == nm, ['log_R', 'log_F', 'log_M']].median()
        ax.scatter([cen.log_R], [cen.log_F], [cen.log_M], s=260, c=KM_COL[nm], edgecolors='k', linewidths=1.8, marker='o', depthshade=False)
    rv = [0, 30, 100, 365, 1000, 2000]
    fv = [1, 2, 5, 15, 50, 150]
    mv = [10, 30, 100, 500, 3000, 20000]
    ax.set_xticks(np.log1p(rv)); ax.set_xticklabels([str(v) for v in rv], fontsize=8)
    ax.set_yticks(np.log1p(fv)); ax.set_yticklabels([str(v) for v in fv], fontsize=8)
    ax.set_zticks(np.log1p(mv)); ax.set_zticklabels([f'{v:,}' for v in mv], fontsize=8)
    ax.set_xlabel('Recency (days since last gift)', labelpad=8)
    ax.set_ylabel('Frequency (gifts, 2015-19)', labelpad=8)
    ax.set_zlabel('Monetary (EUR, 2015-19)', labelpad=8)
    ax.view_init(elev=el, azim=az)
handles = [Line2D([0], [0], marker='o', color='w', markerfacecolor=KM_COL[n], markeredgecolor='k', markersize=11,
                  label=f'{n}  ({kmp.loc[n, "Pct_Donors"] * 100:.0f}% donors, {kmp.loc[n, "Pct_Revenue"] * 100:.0f}% revenue)') for n in KM_ORDER]
fig.legend(handles=handles, loc='lower center', ncol=3, fontsize=9.5, frameon=False, bbox_to_anchor=(0.5, -0.03))
fig.suptitle('K-Means personas in recency-frequency-value space (12,000 random donors; large dots = persona medians; log axes)', y=0.96)
save(fig, 'v4_07_kmeans_3d.png')

# --- 08 persona profile ------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(16, 5.8), gridspec_kw={'width_ratios': [1, 1.25]})
ax = axes[0]
x = np.arange(len(KM_ORDER))
ax.bar(x - 0.2, kmp['Pct_Donors'] * 100, 0.4, color=C['gray'], label='% of donors')
ax.bar(x + 0.2, kmp['Pct_Revenue'] * 100, 0.4, color=[KM_COL[n] for n in KM_ORDER], label='% of 5-year revenue', edgecolor='k')
for i, n in enumerate(KM_ORDER):
    ax.text(i - 0.2, kmp.loc[n, 'Pct_Donors'] * 100 + 1, f'{kmp.loc[n, "Pct_Donors"] * 100:.0f}%', ha='center', fontsize=9)
    ax.text(i + 0.2, kmp.loc[n, 'Pct_Revenue'] * 100 + 1, f'{kmp.loc[n, "Pct_Revenue"] * 100:.0f}%', ha='center', fontsize=9, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels([n.replace(' (', '\n(').replace(' Givers', '\nGivers') for n in KM_ORDER], fontsize=8.5)
ax.set_ylabel('%')
ax.set_title('Share of donors vs. share of revenue')
ax.legend()
ax = axes[1]
tbl = pd.DataFrame({
    'Donors': kmp['N'].map('{:,.0f}'.format),
    'Median days\nsince last gift': kmp['Recency_med'].map('{:,.0f}'.format),
    'Median\ngifts': kmp['Frequency_med'].map('{:,.0f}'.format),
    'Median total\n(EUR)': kmp['Monetary_med'].map('{:,.0f}'.format),
    'Median gift\n(EUR)': kmp['AvgGift_med'].map('{:,.1f}'.format),
    'Active\nyears (of 5)': kmp['Active_Years'].map('{:.1f}'.format),
    'Gave\nin 2019': (kmp['Active_2019'] * 100).map('{:.0f}%'.format),
    'Avg\nage*': kmp['Age'].map('{:.0f}'.format),
})
ax.axis('off')
t = ax.table(cellText=tbl.values, rowLabels=[n.replace(' (lapsed)', '') for n in KM_ORDER], colLabels=tbl.columns, loc='center', cellLoc='center')
t.auto_set_font_size(False); t.set_fontsize(9); t.scale(1, 2.4)
for i, n in enumerate(KM_ORDER):
    t[(i + 1, -1)].set_facecolor(KM_COL[n]); t[(i + 1, -1)].set_text_props(fontweight='bold')
ax.set_title('Persona profiles (medians; *age of donors with known age)')
fig.suptitle(f'K-Means (k={K_FINAL}): 17% of donors - the Loyal Core - give about half of the revenue', y=1.02)
fig.tight_layout()
save(fig, 'v4_08_kmeans_personas.png')

# --- 09 value x lifecycle (3D bars + heatmap) --------------------------------
fig = plt.figure(figsize=(18, 8))
ax = fig.add_subplot(1, 2, 1, projection='3d')
LIFE_COL = [C['green'], C['blue'], C['orange'], C['red'], C['gray']]
for j, l in enumerate(LIFE_LAB):
    for i, v in enumerate(VALUE_LAB):
        z = vl_rev.loc[v, l] / 1e6
        yj = len(LIFE_LAB) - 1 - j          # reversed so the tall "Active" bars stand at the back
        ax.bar3d(i - 0.35, yj - 0.35, 0, 0.7, 0.7, z, color=LIFE_COL[j], alpha=0.9, edgecolor='k', linewidth=0.3, shade=True)
ax.set_xticks(range(4)); ax.set_xticklabels([v.replace(' (', '\n(') for v in VALUE_LAB], fontsize=8)
ax.set_yticks(range(5)); ax.set_yticklabels([l.replace(' (', '\n(') for l in LIFE_LAB[::-1]], fontsize=8)
ax.set_zlabel('Historical revenue 2015-19 (EUR M)')
ax.set_xlabel('Lifetime value tier', labelpad=14)
ax.set_ylabel('Lifecycle', labelpad=16)
ax.view_init(elev=26, azim=-52)
ax.set_title('Where the money sits (EUR M)')
ax = fig.add_subplot(1, 2, 2)
annot = np.array([[f'{vl_n.iloc[i, j]:,}\n{vl_rev.iloc[i, j] / 1e6:.1f}M' for j in range(5)] for i in range(4)])
sns.heatmap(vl_rev / 1e6, annot=annot, fmt='', cmap='YlOrRd', ax=ax, cbar_kws={'label': 'Historical revenue (EUR M)'},
            linewidths=1.5, linecolor='white', annot_kws={'fontsize': 10})
ax.set_xticklabels([l.replace(' (', '\n(') for l in LIFE_LAB], rotation=0, fontsize=9)
ax.set_yticklabels(VALUE_LAB, rotation=0)
ax.set_xlabel('Lifecycle (cell text: donors / EUR M)')
ax.set_ylabel('Lifetime value tier (EUR 2015-19)')
ax.set_title('Value x lifecycle matrix (mutually exclusive cells)')
ax.grid(False)
ax.add_patch(plt.Rectangle((2, 2), 3, 2, fill=False, edgecolor=C['dark'], lw=3))
fig.suptitle(f'{len(lapsed_big):,} High/Major donors are no longer active (EUR {lapsed_big["Monetary"].sum() / 1e6:.1f}M historical) - outlined cells', y=1.0)
fig.tight_layout()
save(fig, 'v4_09_value_lifecycle.png')

# --- 10 cohort 3D bars --------------------------------------------------------
fig = plt.figure(figsize=(11, 8))
ax = fig.add_subplot(111, projection='3d')
ccol = [C['dark'], C['blue'], C['teal'], C['orange']]
for ci, c in enumerate(YEARS[:-1]):
    yc = len(YEARS[:-1]) - 1 - ci                  # oldest cohort (tallest bars) at the back
    for k_ in range(1, 2019 - c + 1):              # year 1 is always 100% by definition -> skip it
        z = cohort.loc[c, c + k_] * 100
        ax.bar3d(k_ - 1 - 0.35, yc - 0.35, 0, 0.7, 0.7, z, color=ccol[ci], alpha=0.92, edgecolor='k', linewidth=0.3)
        ax.text(k_ - 1, yc, z + 5, f'{z:.0f}%', ha='center', fontsize=9, fontweight='bold')
ax.set_xticks(range(4)); ax.set_xticklabels(['Year 2', 'Year 3', 'Year 4', 'Year 5'])
ax.set_yticks(range(4)); ax.set_yticklabels([f'{c} cohort' for c in YEARS[:-1][::-1]])
ax.set_zlabel('% of cohort still giving')
ax.set_zlim(0, 80)
ax.view_init(elev=24, azim=-58)
ax.set_title('Retention by cohort: % still giving in year 2-5 after the first gift')
save(fig, 'v4_10_cohort_3d.png')

# --- 11 model validation -----------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(15, 11))
ax = axes[0, 0]
d = dec_tab.sort_index()
ax.plot(d.index, d['pred'] * 100, 's--', color=C['gray'], label='Predicted')
ax.plot(d.index, d['actual'] * 100, 'o-', color=C['blue'], lw=2.5, label='Actually gave in 2019')
ax.set_xlabel('Score decile (10 = highest predicted probability)')
ax.set_ylabel('% who gave in 2019')
ax.set_xticks(range(1, 11))
ax.set_title(f'Out-of-time test (trained on 2018 target): AUC {auc_model:.3f}')
ax.legend()
ax = axes[0, 1]
ax.plot(cut, g_rev_m * 100, color=C['red'], lw=2.8, label='Model: probability x typical gift')
ax.plot(cut, g_rev_b * 100, color=C['orange'], lw=2, label='Simple heuristic (gave last year, # gifts)')
ax.plot(cut, cut, color=C['gray'], ls='--', label='Random contact')
ax.set_xlabel('% of donors contacted (best-ranked first)')
ax.set_ylabel('% of 2019 revenue captured\n(each gift capped at EUR 1,000)')
ax.set_title('Gains curve: revenue captured by the contact list')
ax.legend(loc='lower right', fontsize=9)
ax.annotate(f'Top 20%: {g_rev_m[19] * 100:.0f}% (model)\nvs {g_rev_b[19] * 100:.0f}% (heuristic)', xy=(20, g_rev_m[19] * 100), xytext=(32, 28),
            arrowprops=dict(arrowstyle='->'), fontsize=10)
ax = axes[1, 0]
NICE = {'count_l1': 'Gifts last year', 'streak': 'Years in a row', 'age': 'Age', 'years_active_win': 'Active years (of 3)',
        'count_l2': 'Gifts 2 yrs ago', 'count_total': 'Gifts, 3-yr total', 'count_l3': 'Gifts 3 yrs ago', 'region': 'Region',
        'logsum_l1': 'Amount last year', 'logsum_total': 'Amount, 3-yr total', 'avg_gift': 'Average gift'}
top_imp = imp.head(8)[::-1]
ax.barh([NICE.get(i, i) for i in top_imp.index], top_imp.values, color=C['blue'])
ax.set_xlabel('Drop in AUC when the feature is shuffled')
ax.set_title('What the model relies on')
ax = axes[1, 1]
qv = q_tab['observed_early2020'] * 100
ax.bar([s.split(' ')[0] for s in q_tab.index], qv, color=[C['light'], C['light'], C['teal'], C['teal'], C['green']])
for i, v in enumerate(qv):
    ax.text(i, v + 0.5, f'{v:.1f}%', ha='center', fontweight='bold')
ax.set_xlabel('Predicted-probability quintile for 2020 (Q5 = highest)')
ax.set_ylabel('% with a payment dated 1 Jan - 13 Feb 2020')
ax.set_title(f'Reality check on early-2020 payments (AUC {auc20:.2f})')
fig.suptitle('Propensity model: validated on a later year and on real early-2020 payments', y=1.0)
fig.tight_layout()
save(fig, 'v4_11_model_validation.png')

# --- 12 priority map -----------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
for ax, pool_df, top, score, ttl in [
        (axes[0], ret_pool, ret_list, 'Value_At_Risk', 'Retention: gave in 2019, no 2020 payment yet'),
        (axes[1], win_pool, win_list, 'Expected_Value_2020', 'Win-back: lapsed donors with revival potential')]:
    s = pool_df.sample(min(25000, len(pool_df)), random_state=SEED)
    ax.scatter(s['P_Gift_2020'] * 100, s['Typical_Gift'], s=4, c=C['light'], alpha=0.35, label='All donors in the pool (sample)')
    ax.scatter(top['P_Gift_2020'] * 100, top['Typical_Gift'], s=7, c=C['red'], alpha=0.7, label='Top 5,000 on the priority list')
    ax.set_yscale('log')
    ax.set_xlabel('Predicted probability of a gift in 2020 (%)')
    ax.set_ylabel('Typical annual gift (EUR, capped at 1,000, log scale)')
    ax.set_title(ttl)
    ax.legend(markerscale=3, fontsize=9, loc='lower right')
fig.suptitle('Who to contact first: high typical value AND meaningful uncertainty (retention) or revival chance (win-back)', y=1.02)
fig.tight_layout()
save(fig, 'v4_12_priority_map.png')

# --- 13 executive summary -----------------------------------------------------
fig = plt.figure(figsize=(16, 9))
fig.text(0.5, 0.955, 'DONOR SEGMENTATION - THE SIX NUMBERS THAT MATTER', ha='center', fontsize=21, fontweight='bold', color=C['dark'])
fig.text(0.5, 0.915, f'{N:,} donors | EUR {total_rev / 1e6:.1f}M donated 2015-2019 | RFM + K-Means + Value x Lifecycle + propensity model',
         ha='center', fontsize=11.5, color=C['gray'])
tiles = [
    (f'{top_share[0.05] * 100:.0f}%', f'of revenue comes from the top 5% of donors\n(bottom half of donors: {bottom50_share * 100:.0f}%)', C['red']),
    (f'{band_n.loc[2016, "100-1,000"] / 1000:.0f}k → {band_n.loc[2018, "100-1,000"] / 1000:.0f}k → {band_n.loc[2019, "100-1,000"] / 1000:.0f}k',
     'donors giving EUR 100-1,000 per year\n(2016 → 2018 → 2019): the real swing factor', C['orange']),
    (f'{cohort.loc[2016, 2017] * 100:.0f}%', 'of new donors give again in year 2\n(then it flattens at ~1/3)', C['purple']),
    (f'{ret_gifts.loc[1.0, "mean"] * 100:.0f}% → {ret_gifts.loc[5.0, "mean"] * 100:.0f}%', 'retention with 1 gift vs 5 gifts in a year:\nthe 2nd/3rd gift is the lever', C['teal']),
    (f'{kmp.loc["Loyal Core", "Pct_Donors"] * 100:.0f}% = {kmp.loc["Loyal Core", "Pct_Revenue"] * 100:.0f}%', 'K-Means "Loyal Core": share of donors\nequals share of revenue', C['green']),
    (f'{len(lapsed_big):,}', f'High/Major donors no longer active\n(EUR {lapsed_big["Monetary"].sum() / 1e6:.1f}M historical, {len(atrisk_big):,} of them last gave in 2018)', C['blue']),
]
for i, (big_, small_, col) in enumerate(tiles):
    cx = 0.18 + (i % 3) * 0.32
    cy = 0.68 - (i // 3) * 0.36
    fig.patches.append(plt.Rectangle((cx - 0.15, cy - 0.15), 0.30, 0.31, transform=fig.transFigure, facecolor='#f7f7f7', edgecolor=col, lw=3))
    fig.text(cx, cy + 0.05, big_, ha='center', va='center', fontsize=29, fontweight='bold', color=col)
    fig.text(cx, cy - 0.07, small_, ha='center', va='center', fontsize=11, color=C['dark'])
fig.text(0.5, 0.045, f'Model check: ranks donors on later-year data (AUC {auc_model:.2f}) and early-2020 payments (AUC {auc20:.2f}). '
         'Amounts assumed EUR; data audit notes in README.', ha='center', fontsize=10, color=C['gray'])
save(fig, 'v4_13_executive_summary.png')

# ----------------------------------------------------------------------------
# 10. INTERACTIVE 3D (HTML, rotate/zoom live in the presentation)
# ----------------------------------------------------------------------------
sec('10. INTERACTIVE 3D')
fig_i = go.Figure()
for seg, g in cube.groupby('Seg'):
    fig_i.add_trace(go.Scatter3d(
        x=g.R_Score, y=g.F_Score, z=g.M_Score, mode='markers', name=seg,
        marker=dict(size=4 + 34 * np.sqrt(g.N / cube.N.max()), color=SEG_COL[seg], opacity=0.85, line=dict(width=0.5, color='black')),
        text=[f'{seg}<br>R{r} F{f} M{m}<br>{n:,} donors<br>EUR {v / 1e6:.2f}M' for r, f, m, n, v in zip(g.R_Score, g.F_Score, g.M_Score, g.N, g.Rev)],
        hoverinfo='text'))
fig_i.update_layout(title='RFM cube - bubble = donors in the score cell (hover for details)', template='plotly_white', height=760,
                    scene=dict(xaxis_title='Recency score (5 = recent)', yaxis_title='Frequency score', zaxis_title='Monetary score'))
fig_i.write_html('v4_rfm_cube_interactive.html', include_plotlyjs=True)
fig_k = go.Figure()
vs = df.sample(15000, random_state=SEED)
for nm in KM_ORDER:
    g = vs[vs['KMeans_Persona'] == nm]
    fig_k.add_trace(go.Scatter3d(
        x=g['Recency'], y=g['Frequency'], z=g['Monetary'], mode='markers', name=nm,
        marker=dict(size=2.2, color=KM_COL[nm], opacity=0.5),
        text=[f'{nm}<br>last gift {r:.0f} days ago<br>{f:.0f} gifts<br>EUR {m:,.0f} total' for r, f, m in zip(g['Recency'], g['Frequency'], g['Monetary'])],
        hoverinfo='text'))
fig_k.update_layout(title='K-Means personas (15,000 random donors; log axes)', template='plotly_white', height=760,
                    scene=dict(xaxis=dict(title='Recency (days)', type='log'), yaxis=dict(title='Frequency (gifts)', type='log'),
                               zaxis=dict(title='Monetary (EUR)', type='log')))
fig_k.write_html('v4_kmeans_3d_interactive.html', include_plotlyjs=True)
print('Saved v4_rfm_cube_interactive.html, v4_kmeans_3d_interactive.html')

# ----------------------------------------------------------------------------
# 11. EXPORTS
# ----------------------------------------------------------------------------
sec('11. EXPORTS')
out_cols = ['Customer Number', 'Recency', 'Frequency', 'Monetary', 'Avg_Gift', 'Active_Years', 'R_Score', 'F_Score', 'M_Score',
            'RFM_Segment', 'KMeans_Persona', 'Value_Tier', 'Lifecycle', 'P_Gift_2020', 'Typical_Gift', 'Expected_Value_2020', 'Value_At_Risk']
df[out_cols].round(4).to_csv('v4_segmentation_results.csv.gz', sep=';', decimal=',', index=False, compression='gzip')
vl_long = pd.concat([vl_n.stack().rename('Donors'), (vl_rev.stack() / 1).rename('Historical_Revenue_EUR')], axis=1).reset_index()
vl_long.columns = ['Value_Tier', 'Lifecycle', 'Donors', 'Historical_Revenue_EUR']
vl_long.round(2).to_csv('v4_value_lifecycle_matrix.csv', sep=';', decimal=',', index=False)
metrics = pd.concat([kmetrics.assign(kind='kmeans'), pd.DataFrame([{'kind': 'model', 'k': np.nan, 'silhouette': np.nan,
                     'calinski_harabasz': np.nan, 'davies_bouldin': np.nan, 'auc_oot_2019': auc_model, 'auc_baseline_2019': auc_base,
                     'auc_vs_early_2020': auc20, 'bootstrap_ari_mean': np.mean(aris), 'bootstrap_ari_std': np.std(aris)}])])
metrics.round(4).to_csv('v4_validation_metrics.csv', sep=';', decimal=',', index=False)
with open('v4_insight_log.txt', 'w') as fh:
    fh.write('\n'.join(LOG) + '\n')
print(f'Wrote v4_insight_log.txt ({len(LOG)} entries) and CSV exports.')
print('\nDONE')

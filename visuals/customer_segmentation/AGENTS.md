# AGENTS.md — Donor Segmentation (DS4BC FHK)

Operational guide for agents working in `visuals/customer_segmentation/`.
Read this before changing scripts, thresholds, or outputs.

---

## 1. Current deliverable

The **active** analysis is **v4** (`customer_segmentation_analysis_v4.py`, report `README.md`). v3 (`README_v3.md`) is preserved. v4 keeps the required RFM + K-Means pair, adds a data audit, revenue/retention analysis, a Value × Lifecycle matrix, 3D graphics (static PNG **and** interactive HTML), and an out-of-time-validated propensity model.

- **Audience:** study project / presentation by one person using the visuals as slide content
- **Run:** `python3 customer_segmentation_analysis_v4.py` from this directory (~1–2 min, seed 42). Needs numpy, pandas, scikit-learn, matplotlib, seaborn, scipy, plotly (see README §9).
- **All v4 outputs are prefixed `v4_`**; every README number comes from `v4_insight_log.txt`. After any change, rerun and re-sync README.
- **Assumptions in force (v4):** amounts labelled EUR (unconfirmed — amounts look like round asks × 0.75), snapshot `2019-12-31` for yearly data, payments dated Jan–Feb 2020 are real (donors treated as active), **COUNT2015 is halved** (all 2015 counts are even; switch `HALVE_2015_COUNT`), implausible birth dates (<18/>100) = unknown.
- **Verified v3 corrections:** (1) 2015 counts were doubled in v1–v3; (2) "new donors" are partly returning donors (penultimate date); (3) revenue swings are driven by the €100–1,000 donor band, not only mega gifts; (4) Gender has a third value `family`.

**v1, v2 and v3 are intentionally preserved. Do not delete them.** The v3 section below is kept for reference; its frequency-based numbers (e.g. A1 avg F = 29) are inflated by the 2015 count issue.

---

## 1b. v3 deliverable (legacy, kept for reference)

v3 was built around the decision: **who should we contact next, why, and with what action?**

- **Main script:** `customer_segmentation_analysis_v3.py`
- **Main report:** `README_v3.md`
- **Visual format:** static PNG only (v4 additionally ships interactive HTML for 3D views because the user wants 3D graphics for the presentation)

---

## 2. Quick start

Run **from this directory** — all paths are relative.

```bash
cd visuals/customer_segmentation
python3 customer_segmentation_analysis_v3.py
```

- Runtime: roughly 2–3 minutes on a laptop (406k rows, K-Means bootstrap).
- Random seed: `42` (global). K-Means and bootstrap are deterministic.
- If you hit the NumPy/pandas binary mismatch seen on this machine:

```bash
pip install "numpy<2" --force-reinstall -q
pip install seaborn scikit-learn -q
```

---

## 3. Source data

File: `Customer Segmentation Test DS4BC FHK_Dataset.csv`

| Property | Value |
|---|---|
| Rows | 406,734 (unique `Customer Number`, no duplicates) |
| Columns | 21 |
| Delimiter | `;` |
| Decimal separator | `,` |
| Date format | `dd.mm.yyyy` |

Load recipe used by v3:

```python
df = pd.read_csv('Customer Segmentation Test DS4BC FHK_Dataset.csv', sep=';', decimal=',')
```

`low_memory=False` is optional but suppresses a `DtypeWarning` caused by mixed types in `Date of Birth` and `Postcode`.

### Column notes / traps

- `MERCHANDIESE2017` and `MERCHANDIESE2018` are **misspelled in the source** (not `MERCHANDISE...`). Keep the misspelling when reading.
- `Date of Birth` is `dd.mm.yyyy`; some rows are blank. Missing **155,491 (38.2%)**.
- `Postcode` missing **9,176 (2.3%)**. Region is first digit (Austrian PLZ).
- `PenultimatePaymentDate` missing **44,699 (11.0%)**.
- **27,259** rows have `LastPaymentDate > 2019-12-31`. v3 clips recency to 0; this is an unconfirmed data-quality assumption.
- `Gender` values are `female` / `male` / `family` (19,363); no blanks.
- **`COUNT2015` is doubled** (every non-zero value even, min 2); v4 halves it. v1–v3 did not.
- `LastPaymentDate` runs to **2020-02-13**; the 27,259 post-2019 dates are all Jan–Feb 2020.
- The `.xlsx` data dictionary has a single sheet: `Segmentation Test DS4BC FHK` (21 fields, 2 columns).

---

## 4. Version history (what exists and why)

| Version | File | Status | What it is |
|---|---|---|---|
| v1 | `customer_segmentation_analysis.py` | Legacy | First pass. Flawed RFM tie handling (`rank(method='first')`), "Others" catch-all (~28%), micro-clusters from outliers. Kept for comparison. |
| v2 | `customer_segmentation_analysis_v2.py` | Legacy/reference | Methodological rebuild: tie-aware RFM, 10 segments, winsorized K-Means, GMM, bootstrap, drivers, scenarios. Solid but **descriptive**; user found it uninsightful. |
| v3 | `customer_segmentation_analysis_v3.py` | Legacy (previous active) | Decision-oriented: revenue volatility anatomy, donor pipeline, hidden high-potential action segments, outreach priority. RFM + K-Means retained as supporting validation. Known issues: doubled 2015 counts, A5 empty, "mega-gift-driven" headline only partly true. |
| v4 | `customer_segmentation_analysis_v4.py` | **Active** | Data audit + fixes, concentration/bridge/migration/cohort/retention analyses, RFM + log-scaled K-Means (k=5, bootstrap ARI 0.94), Value × Lifecycle matrix, 3D (RFM cube, K-Means space, bars; PNG + HTML), propensity model (AUC 0.814 out-of-time, 0.78 on early-2020 payments), priority CSVs. |

Do not "fix" v1/v2/v3 unless explicitly asked. Add new work to v4 (or a clearly named v5).

### v4 gotchas
- Shell on this machine: macOS BSD `sed` needs `sed -i ''`; default `python3` has no pandas — a venv (e.g. `uv venv /tmp/segenv --python 3.12`) was used.
- K-Means personas are **named by rule from their measured profile** inside the script; the silhouette is flat for k=3–8 (README says so honestly). Do not claim k=5 is the statistical optimum.
- The propensity model must never use `LastPaymentDate`/`PenultimatePaymentDate` as features (leakage). Early-2020 payments (`Gave_2020`) are the independent check.
- Priority lists are heuristic (no cost/uplift data). Do not call them ROI.
- `v4_segmentation_results.csv.gz` is ~8 MB; the interactive HTML files are ~5–7 MB each.

---

## 5. v3 approach

### 5.1 Feature engineering

- `Recency` = days from `LastPaymentDate` to `2019-12-31`, clipped at 0.
- `Frequency` = sum of `COUNT2015..COUNT2019`.
- `Monetary` = sum of `SUM2015..SUM2019`.
- `Avg_Donation` = Monetary / Frequency (0 if Frequency 0).
- `Active_Years` = number of years with a donation.
- `Merch_Buyer` = 1 if any merchandise year is true.
- `Age` = age at reference date; median-imputed (71.8) with `Age_Unknown` flag.
- `Sum_Trend` = OLS slope of yearly donation sums, winsorized 1/99.
- `First_Active_Year`, `Last_Active_Year` from yearly activity flags.

### 5.2 RFM (required)

- Percentile rank with `method='average'` → tied donors get identical scores.
- Fixed bins `[0, 0.2, 0.4, 0.6, 0.8, 1.01]` (avoids `qcut` duplicate-edge failure on heavy ties).
- Recency is inverted (most recent = 5).
- 10-segment rule framework, **no "Others" catch-all**.

Distribution check (v3): R score is near-balanced (~81k per quintile).

### 5.3 K-Means (required)

- Features: `Recency, Frequency, Monetary, Avg_Donation, Active_Years, Merch_Buyer, Sum_Trend, Age, Age_Unknown`.
- **Winsorize** each feature at 1st/99th percentile.
- **RobustScaler**.
- k selection on 50,000-row random sample; k range 2–7.
- Selection rule: consider `k >= 3`, rank by silhouette (↑), Calinski-Harabasz (↑), Davies-Bouldin (↓), pick best average rank.
- **Selected k = 3** (silhouette 0.550).
- Final fit on all 406,734 rows, `n_init=20`.
- Stability: 15 bootstrap resamples of 30k → **ARI 0.985 ± 0.012**.

### 5.4 Action segments (insight layer)

Function `assign_action()` in the script creates **mutually exclusive** segments by priority (later assignments override earlier ones). Rough priority logic:

1. Active/lapsed major donors (value-based).
2. Lapsed high-value.
3. Slipping loyalists (3+ active years, last active ≤2018, value ≥€100).
4. Frequent small givers (upgrade candidates).
5. Recent light / recent micro donors.
6. Active mid-value / low-value.
7. Dormant mid-value / dormant low-value (suppress).

### 5.5 Outreach priority

A manual `priority` dictionary maps each action segment to a 0–100 priority, urgency, recommended action, channel, and KPI. Exported to `outreach_priority.csv` and rendered as `outreach_priority.png`.

Priority is **deliberately transparent and heuristic** — it is not a causal uplift model.

---

## 6. v3 results (as of last run)

### Headline KPIs

| Metric | Value |
|---|---|
| Total revenue 2015–2019 | **€75.34M** |
| Active donors 2015 → 2019 | **224,889 → 182,217** |
| New donors 2016 → 2019 | **75,695 → 28,655** |
| 2015 donors not active in 2019 | **122,012 (54.3% of 2015 base)** |
| Their 2015 revenue / 5-yr value | **€8.58M / €17.58M** |
| 2019 revenue from donors >€1,000 | **€6.22M = 33.0%** (805 donors) |
| 2019 revenue from top 20 donors | **€4.28M = 22.7%** |
| Base revenue (≤€1,000) 2016 → 2018 | **€17.45M → €6.34M** |
| Hidden high-potential pool (A2+A3+A4+A6) | **106,427 donors / €22.10M (29.3%)** |
| K-Means k / bootstrap ARI | **3 / 0.985 ± 0.012** |

### Annual revenue

| Year | Active donors | Revenue | Avg gift per active |
|---|---:|---:|---:|
| 2015 | 224,889 | €17.26M | €76.75 |
| 2016 | 219,213 | €20.71M | €94.50 |
| 2017 | 195,179 | €10.08M | €51.64 |
| 2018 | 183,607 | €8.39M | €45.72 |
| 2019 | 182,217 | €18.89M | €103.66 |

### Action segments

| Segment | N | % N | Revenue | % Rev | Avg recency (d) | Avg F |
|---|---:|---:|---:|---:|---:|---:|
| A1. Active Major Donors | 20,465 | 5.03% | €29.13M | 38.67% | 57 | 29.1 |
| B1. Active Mid-Value | 93,744 | 23.05% | €18.37M | 24.38% | 118 | 11.9 |
| A2. Lapsed Major Donors (Win-back) | 4,423 | 1.09% | €8.69M | 11.53% | 818 | 19.5 |
| A3. Lapsed High-Value | 46,761 | 11.50% | €8.61M | 11.43% | 904 | 8.0 |
| A6. Recent Light Donors (2nd gift) | 54,156 | 13.31% | €4.59M | 6.10% | 102 | 2.5 |
| C2. Dormant Low-Value (suppress) | 103,279 | 25.39% | €2.70M | 3.59% | 1,243 | 2.0 |
| C1. Dormant Mid-Value | 21,916 | 5.39% | €1.57M | 2.08% | 1,209 | 3.6 |
| B2. Active Low-Value (automate) | 42,016 | 10.33% | €1.14M | 1.51% | 415 | 3.0 |
| A7. New/Recent Micro Donors | 18,887 | 4.64% | €0.33M | 0.43% | 109 | 1.5 |
| A4. Slipping Loyalists (save now) | 1,087 | 0.27% | €0.21M | 0.28% | 54 | 8.7 |

**A5. Frequent Small Givers is currently empty.** The A1 rule `(Monetary >= 1500) OR (M_Score == 5 AND Monetary >= 500)` absorbs high-frequency small givers whose cumulative value is ≥€500 and recency ≤365. This is a known rule-design issue; see §9.

### RFM summary

| Segment | N | % N | % Rev |
|---|---:|---:|---:|
| Champions | 85,709 | 21.1% | 53.4% |
| Loyal | 60,802 | 14.9% | 17.8% |
| About to Sleep | 59,885 | 14.7% | 6.9% |
| Cannot Lose Them | 18,400 | 4.5% | 6.4% |
| At Risk | 41,410 | 10.2% | 5.3% |
| Potential Loyalist | 28,795 | 7.1% | 4.4% |
| Need Attention | 28,530 | 7.0% | 2.5% |
| Promising | 33,096 | 8.1% | 2.4% |
| Hibernating | 42,994 | 10.6% | 0.8% |
| New Donors | 7,113 | 1.7% | 0.1% |

Champions + Loyal = **36.0% of donors / 71.2% of revenue**.

### K-Means clusters (numbered output; names are interpretive in README)

| Cluster | N | % N | % Rev | Profile |
|---:|---:|---:|---:|---|
| 0 | 352,285 | 86.6% | 37.7% | Mass Market (low value) |
| 1 | 39,168 | 9.6% | 30.3% | Frequent Engaged (F≈30.7, age≈75.9) |
| 2 | 15,281 | 3.8% | 32.0% | Major Donors (M≈€1,577) |

Cluster **names are assigned manually in the README, not in the script**. If cluster order changes on a rerun, re-check the names before publishing.

---

## 7. Output manifest

### v3 (active)

| File | Type | Description |
|---|---|---|
| `customer_segmentation_analysis_v3.py` | code | Active pipeline |
| `README.md` | doc | v3 report/insight narrative |
| `insight_dashboard.png` | viz | Main one-page story |
| `revenue_volatility.png` | viz | Base vs mega-gift revenue |
| `donor_pipeline.png` | viz | Acquisition/retention/lapse |
| `hidden_potential.png` | viz | Actionable pool deep dive |
| `outreach_priority.png` | viz | Who/when/how matrix |
| `rfm_kmeans_validation.png` | viz | Compact RFM/K-Means validation |
| `segmentation_results_v3.csv` | data | Donor-level labels + features |
| `action_segment_summary.csv` | data | Action segment stats |
| `outreach_priority.csv` | data | Priority playbook |
| `rfm_summary_v3.csv` | data | RFM segment stats |
| `kmeans_summary_v3.csv` | data | Cluster stats |
| `insight_log.txt` | data | Machine-readable KPIs |

### Legacy (v1/v2 — do not overwrite)

v2: `customer_segmentation_analysis_v2.py`, `segmentation_results_v2.csv`, `rfm_summary_v2.csv`, `kmeans_summary_v2.csv`, `validation_metrics.csv`, `driver_coefficients.csv`, `analysis_log.txt`, `executive_dashboard.png`, `rfm_grid_and_segments.png`, `segment_personas.png`, `cohort_retention.png`, `segment_migration.png`, `validation_dashboard.png`, `drivers_and_scenarios.png`.

v1: `customer_segmentation_analysis.py`, `eda_overview.png`, `rfm_segmentation.png`, `kmeans_optimal_k.png`, `kmeans_segmentation.png`, `rfm_vs_kmeans_comparison.png`, `temporal_analysis.png`, `geographic_analysis.png`, `customer_segmentation_results.csv`, `rfm_segment_summary.csv`, `kmeans_segment_summary.csv`, `segment_recommendations.csv`.

---

## 8. Conventions / traps

- **Export format matches source:** CSVs use `sep=';'`, `decimal=','`. Reading them back requires the same arguments.
- **Never hand-edit generated PNG/CSV outputs.** Change the script and rerun.
- **Keep README numbers in sync** with `insight_log.txt` and the CSVs after any rerun.
- `pd.cut` bin upper edge uses `1.01` to include the 100th percentile. Do not change to `1.0` without checking top-bin counts.
- v3 uses a global `C` color dict and `plt.rcParams`; follow the existing style.
- Figure save: `dpi=150`, `bbox_inches='tight'`, `facecolor='white'`.
- Known past bug (fixed): a KPI loop used `val` as the loop variable, shadowing the validation DataFrame and crashing the validation plot. Use distinct names (`kpi_val`).
- `band()` is applied per band per year; this is fine but is ~20 passes. It can be vectorized if runtime matters.
- `assign_action()` uses override ordering. Changing one rule can silently reclassify another segment — always re-print the action summary and priority table after edits.
- K-Means clustering features exclude `Age` imputation bias via `Age_Unknown`, but Age is still median-imputed for 38.2% of donors.
- The K-Means "Frequent Engaged" label is an interpretation; the script only outputs cluster IDs.

---

## 9. Known issues / open questions

1. **Confirm the 2019 mega-gifts.** One record has a **€2.4M** 2019 donation; top 20 = 22.7% of 2019 revenue. Verify these are real donations and not data errors. This drives the "volatility" insight.
2. **Confirm currency = EUR** (Austrian postcodes strongly suggest it; not stated).
3. **Confirm the snapshot date** (`2019-12-31`) and the 27,259 future-dated `LastPaymentDate` values. If they are 2020 payments, the recency baseline shifts.
4. **A5 is empty** (see §6). To fix, separate "major donor" from "frequent small giver" more cleanly — e.g. use average/max gift or require high `Avg_Donation`, not just cumulative `Monetary`.
5. **A1 absorbs high-frequency donors.** A1 avg frequency is 29; the rule conflates "major gift" with "frequent engaged." Consider a max-gift or avg-gift condition.
6. **No campaign cost/channel data**, so ROI is directional. Add costs before making net-ROI claims.
7. **No 2020+ data**; post-2019 behaviour and COVID effects are unobserved.
8. **Action rules are heuristic.** Thresholds (€1,500 major cutoff, 365-day recency, €100 slipping-loyalist value) should be calibrated with the client.
9. **Base-only sensitivity view** (exclude >€1,000 gifts) was discussed but not yet added to the dashboard; useful if mega-gift validity is uncertain.
10. **Data enrichment** recommended in README §5 (campaign cost/channel, 2020+ transactions, full geocode, wealth/estate indicators, consent/response history).

---

## 10. Guidance for future agents

- **Start with `README.md` (v4) and `v4_insight_log.txt`.** The sections below §10 intro describe v3 and are legacy context.
- Start by reading `README.md` (v3) and `insight_log.txt`. Do not re-derive everything from scratch unless asked.
- If asked for more "insight," prefer **decision-relevant** additions (who/what/when/expected value) over more segment descriptions.
- If asked to improve methodology, keep the required pair: at least **two segmentation approaches** (RFM + K-Means already satisfy this). Add validation (stability, model comparison) rather than just new clusters.
- If asked to change thresholds, rerun the full script and update **all** downstream numbers in README §1/§6.
- If asked for a client presentation, lead with: (1) revenue volatility is mega-gift-driven, (2) base donors are leaking (122k lost since 2015), (3) the €22.1M hidden-potential pool and the priority matrix.
- Keep the tone non-profit fundraising (retention, legacy, major gifts, reactivation), not commercial.

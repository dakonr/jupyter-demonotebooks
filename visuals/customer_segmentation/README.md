# Donor Segmentation (v4) — DS4BC FHK

**Data:** 406,734 donors, 2015–2019 (yearly gift counts/sums, merchandise flag, gender, date of birth, postcode, last/penultimate payment date). **€75.34M** donated in total.
**Required methods:** RFM segmentation + K-Means clustering, both validated and compared.
**Added in v4:** data audit, revenue/retention analysis, a Value × Lifecycle matrix, 3D graphics, and a propensity model validated on a later year.

> v1–v3 are preserved. The previous report is `README_v3.md`. **v4 corrects three v3 statements** (see §6). Every number below is written by `customer_segmentation_analysis_v4.py` into `v4_insight_log.txt`.

![Executive summary](v4_13_executive_summary.png)

---

## 1) Insights

### 1.1 A small group carries the revenue
- Top **5%** of donors = **47%** of 5-year revenue; top 1% = 29%; top 0.1% (406 donors) = 18%. Bottom half of donors = **8%**. Gini = 0.70.
- The 1,456 donors with ≥€2,500 lifetime giving (0.36%) = **23%** of revenue.
- The median donor gave **€65** over five years; 60% of donors active in 2019 gave €50 or less.

![Concentration](v4_01_concentration.png)

### 1.2 The revenue rollercoaster is a mid-level-donor story (corrects v3)
Revenue: 2015 €17.3M → 2016 €20.7M → **2017 €10.1M → 2018 €8.4M → 2019 €18.9M**.

- Donors giving **€100–1,000 per year**: 35k → 44k → **15.5k → 10.4k → 33.7k**. Revenue from this group: €7.0M → 9.9M → 3.2M → 2.1M → 7.1M.
- Donors giving up to €100 per year are steadier (189k → 174k → 179k → 173k → 148k).
- In 2016→2017 only **26%** of the mid-level donors stayed in the band; **54%** dropped to ≤€100 and 19% gave nothing. The −€10.6M bridge is mostly “retained donors gave less” (−€7.4M) and lost donors (−€5.5M); mega donors contribute only −€0.4M.
- In 2018→2019, 20k donors moved from ≤€100 up into the €100–1,000 band; “retained donors gave more” = +€6.0M, new/returning +€3.6M, mega donors +€3.0M.
- Mega donors exist (106 donors with a >€10k year = **14%** of 5-year revenue; one 2019 gift of €2.4M), but they are **not** the main driver of the swings.
- Observation (hypothesis, not proof): donations per active donor stay flat at ~2.2/yr, while the **average gift** goes €41.9 (2016) → €23.4 → €20.6 → **€48.1** (2019). Single-gift amounts are on a standard ladder (92% multiples of €7.5 in 2019 vs 28–30% in 2016–17). This points to changed **ask amounts/campaign design** rather than donor behaviour. *Verify with the fundraising team.*

![Rollercoaster](v4_02_revenue_rollercoaster.png)
![Migration](v4_03_band_migration.png)

### 1.3 Retention: the cliff is year 2, and repeat giving is the lever
- Only **37%** of 2016’s new donors gave again in 2017 (2017 cohort: 35%, 2018 cohort: 36%); afterwards the curve flattens around one third. The 2015 base (existing donors) retains 64% → 46% by 2019.
- Pooled over four year-to-year transitions (822,888 donor-years), probability of giving again: **48%** with 1 gift in the year → 70% (2) → 83% (3) → **92%** (5). By years in a row: 52% → 68% → 77% → 82%.
- Age: 47% (≤40) rising to 73% (71–80). Region barely matters (60–66%). **Merchandise buyers retain worse (48% vs 63%)** — do not assume shop buyers are loyal.
- These are associations, not proof that an extra gift *causes* loyalty.

![Cohorts](v4_04_cohorts_acquisition.png)
![Drivers](v4_05_retention_drivers.png)

### 1.4 “New” donors are not always new (corrects v3)
`PenultimatePaymentDate` shows earlier payments before 2015: **28%** of the “new in 2016” and **44%** of the “new in 2019” donors are known returning donors. Truly first-time donors (upper bound) fell **54.6k (2016) → 16.0k (2019)** — the decline is real and steeper than v3’s 76k → 29k suggested in relative terms.

### 1.5 Who are the donors? (age, region)
- Among donors with a plausible birth date (62%), **55% are ≥70 years old and give 59%** of that group’s revenue → legacy/major-gift relevance.
- Vienna donors are worth more: average value (each year capped at €10k) **€208 vs €155** elsewhere.

---

## 2) Required method 1 — RFM (tie-aware, 10 segments)

Percentile ranks with ties sharing the same score; fixed bins; recency inverted. **Champions + Loyal = 38% of donors, 73% of revenue.**

| RFM segment | Donors | % donors | % revenue |
|---|---:|---:|---:|
| Champions | 89,115 | 21.9% | 54.7% |
| Loyal | 65,807 | 16.2% | 18.4% |
| At Risk | 52,890 | 13.0% | 6.6% |
| Cannot Lose Them | 17,162 | 4.2% | 6.1% |
| About to Sleep | 51,143 | 12.6% | 5.9% |
| Need Attention | 45,607 | 11.2% | 3.4% |
| Potential Loyalist | 16,343 | 4.0% | 2.5% |
| Promising | 21,307 | 5.2% | 1.5% |
| Hibernating | 41,494 | 10.2% | 0.8% |
| New Donors | 5,866 | 1.4% | 0.1% |

![RFM cube](v4_06_rfm_cube_3d.png)

*Interactive version (rotate/zoom in a browser): `v4_rfm_cube_interactive.html`.*

## 3) Required method 2 — K-Means (log-scaled, k = 5)

Features: log recency, log frequency, log total, log average gift, active years (age is *not* used: 38% unknown).

| Persona | Donors | % donors | % revenue | Gave in 2019 |
|---|---:|---:|---:|---:|
| **Loyal Core** | 70,591 | 17.4% | **50.1%** | 96% |
| Recent Starters | 44,154 | 10.9% | 3.7% | 92% |
| Fading Regulars | 90,052 | 22.1% | 14.7% | 53% |
| Lapsed Larger Givers | 68,606 | 16.9% | 27.4% | 19% |
| One-Time Small Givers (lapsed) | 133,331 | 32.8% | 4.1% | 10% |

**Honest validation:** silhouette is highest for k=2 (0.40, the trivial active/lapsed split) and then flat at ≈0.28–0.30 for k=3…8: donor behaviour is a continuum, not clear blobs. k=5 was chosen because the personas call for different actions, **not** because it is the statistical optimum. Reproducibility is good: bootstrap ARI **0.94 ± 0.07** (15 resamples).
**RFM vs K-Means:** ARI 0.27, NMI 0.41 — moderate agreement. Both identify the same core (loyal, high-value) and the lapsed mass, but they cut the middle differently; RFM is easier to operate, K-Means shows value structure (e.g. the *Lapsed Larger Givers* = 17% of donors but 27% of revenue).

![Personas](v4_08_kmeans_personas.png)
![K-Means 3D](v4_07_kmeans_3d.png)

*Interactive version: `v4_kmeans_3d_interactive.html`.*

## 4) Value × Lifecycle matrix (replaces v3’s rule-override “action segments”)

Mutually exclusive cells: lifetime value tier × lifecycle (people who paid in Jan–Feb 2020 count as active).

- **4,459 High/Major donors (≥€500 lifetime) are no longer active — €8.8M historical.** 2,048 of them (€4.4M) last gave in 2018 and are the most recoverable.
- A further 43,960 Mid-tier donors (€100–499) are inactive (€8.4M historical).
- Low tier (<€100) = 62% of donors but 13% of revenue.

![Value x lifecycle](v4_09_value_lifecycle.png)
![Cohort 3D](v4_10_cohort_3d.png)

## 5) Propensity model and priority lists

Gradient boosting predicts “will this donor give in year t?” from the three years before t plus age, gender, region (no use of last-payment dates → no leakage).

| Check | Result |
|---|---|
| Trained on target 2018, **tested on 2019** (323,364 donors) | **AUC 0.814** (simple heuristic: 0.797) |
| Top decile / bottom decile gave in 2019 | 93% / 10% (base rate 46%) |
| Contact the top 20% by *probability × typical gift* | captures **64%** of 2019 revenue (each gift capped at €1,000) vs 52% for the heuristic, 20% at random |
| Value-at-risk ranking: top 20% of 2018 donors | holds 57% of the value that actually lapsed (value-only ranking: 47%) |
| Real **early-2020 payments** (1 Jan–13 Feb), 300,936 donors scored | AUC **0.78**; 25.0% in the top quintile vs 1.8% in the bottom |

Main drivers: gifts last year, years in a row, age. Predicted probabilities are annual; the early-2020 check validates the *ranking*, not the absolute level.

Outputs: `v4_priority_retention_top5000.csv` (gave 2019, ranked by value at risk) and `v4_priority_winback_top5000.csv` (lapsed, ranked by expected value). These are **heuristic prioritisation lists, not uplift estimates** — no campaign or cost data exist.

![Model](v4_11_model_validation.png)
![Priority map](v4_12_priority_map.png)

## 6) Data audit — what changed vs v1–v3

1. **COUNT2015 is doubled (high confidence).** All 224,889 non-zero 2015 counts are even (2, 4, 6…) vs ~29% in 2016–2019, and halved they match the 2016–2019 gift-count distribution almost exactly. v4 halves it (switch `HALVE_2015_COUNT`). v1–v3 used the doubled value, which inflated frequency (e.g. v3’s “Avg F = 29”). Sensitivity: 10.9% of donors change RFM segment (ARI 0.83). `SUM` columns are unaffected.
2. **Extract date ≈ 13 Feb 2020.** 27,259 payments are dated 1 Jan–13 Feb 2020 (real, not errors). v4 treats these donors as active. 4,236 donors without a 2019 gift already gave again in early 2020 → they are not “lapsed”.
3. **“New donor” ≠ first-time** (§1.4). The window starts in 2015.
4. **v3’s headline “volatility is mega-gift-driven” is only partly right**: mega gifts matter (14% of revenue) but the 2016→2018 collapse and 2019 rebound are a €100–1,000-donor effect (§1.2).
5. Gender has a third value, **“family”** (19,363), not blanks. 634 birth dates are implausible (<18 or >100 years) and treated as unknown, not imputed.
6. Amounts look like round euro asks × 0.75 (€7.5, 15, 22.5, 30, 45, 75, 150 ≈ €10, 20, 30, 40, 60, 100, 200 × 0.75). The currency/unit is therefore **unconfirmed**; all figures are labelled € as an assumption. COUNT/SUM are *sporadic* donations only (per data dictionary); regular/standing-order giving is not in the data, and 1,406 donors’ last COUNT year differs from their last payment date — some “lapsed” donors may still give by other means.

## 7) Limitations
- No campaign, cost, channel or consent data → no ROI or causal claims; thresholds (€100/€500/€2,500 tiers, k=5) are analyst choices.
- 38% have no usable birth date; age findings apply to the known-age group.
- “Lapsed” depends on COUNT/SUM (sporadic gifts only) and on 2015’s corrected counts.
- 2020 probabilities are an extrapolation; COVID effects are unobserved; 105,798 donors whose last gift was before 2017 are not scored.
- Recovery values are historical-value equivalents, not forecasts.

## 8) Suggested presentation flow
1. Executive summary → 2. Concentration → 3. Rollercoaster + migration → 4. Cohorts & retention drivers → 5. RFM cube (3D) → 6. K-Means personas (3D) → 7. Value × Lifecycle → 8. Model validation + priority lists → 9. Data audit/limitations.

## 9) Reproduce

Dependencies are managed centrally for the whole repository with `uv` (see the root [README.md](../../README.md)).
Once, from the repository root: `uv sync`. Then:

```bash
cd visuals/customer_segmentation
../../.venv/bin/python customer_segmentation_analysis_v4.py     # ~1–2 minutes, seed 42
```

Outputs: `v4_01…v4_13_*.png`, `v4_rfm_cube_interactive.html`, `v4_kmeans_3d_interactive.html`, `v4_segmentation_results.csv.gz` (`;` separator, `,` decimal), `v4_priority_*_top5000.csv`, `v4_rfm_summary.csv`, `v4_kmeans_summary.csv`, `v4_value_lifecycle_matrix.csv`, `v4_validation_metrics.csv`, `v4_insight_log.txt`.

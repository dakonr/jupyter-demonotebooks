# Donor Segmentation & Outreach Prioritization (v3) — DS4BC FHK

**Audience:** Technical data team (non-profit fundraising)  
**Data:** 406,734 donors, 2015–2019 (annual donation counts/sums/merchandise, gender, DOB, postcode, last/penultimate payment date)  
**Decision supported:** *Who should we contact next, why, and with what action?*  
**Methods (required):** RFM segmentation (tie-aware) + K-Means clustering (winsorized, validated) — plus an action-oriented opportunity layer.

> v2 (methodology-heavy, descriptive) is preserved as `customer_segmentation_analysis_v2.py` / v2 outputs. v3 reframes the analysis around decisions and insight.

---

## 1) The Insights (what matters)

### Insight 1 — Revenue looks stable only because of mega-gifts; the base is eroding
- Total revenue 2015–2019: **€75.3M** (2015 €17.3M, 2016 €20.7M, 2017 €10.1M, 2018 €8.4M, 2019 €18.9M).
- **2019's spike is not broad-based growth.** Only **805 donors** gave >€1,000 in 2019, but they contributed **€6.22M (33.0%)** of 2019 revenue. The top 20 donors alone contributed **€4.28M (22.7%)** (incl. one €2.4M gift).
- **Base revenue (gifts ≤€1,000) fell from €17.4M (2016) to €6.3M (2018)** and only partially recovered to €12.7M (2019). The small/mid donor engine is weakening.

**Implication:** Do not budget on mega-gift volatility. Protect and rebuild the ≤€1,000 base; treat mega donors as a separate high-touch portfolio.

![Revenue volatility](revenue_volatility.png)

### Insight 2 — The donor pipeline is leaking: acquisition collapsed, 122k 2015 donors are gone
- Active donors: **224,889 (2015) → 182,217 (2019)** (-19%).
- New donor intake collapsed: **75,695 (2016) → 28,655 (2019)**. Reactivations rose (34.6k in 2019) but do not offset the loss.
- Lapsed from previous year remained high (81k in 2016, 65k in 2019).
- **122,012 donors** who gave in 2015 did not give in 2019 (**54.3%** of the 2015 base). They represent **€8.6M in 2015 revenue** and **€17.6M lifetime value** in the observation window.

**Implication:** The primary growth problem is retention + acquisition, not "finding more segments". Every outreach euro should be judged against preventing lapse and converting second gifts.

![Donor pipeline](donor_pipeline.png)

### Insight 3 — Hidden high-potential pool: €22.1M historical value, concretely nameable
Action-oriented segments (mutually exclusive, rule-based on value/recency/frequency/behaviour):

| Priority | Segment | Donors | Hist. revenue | % Rev | Avg recency | Recommended action | Urgency |
|---:|---|---:|---:|---:|---:|---|---|
| 100 | **A1. Active Major Donors** | 20,465 | €29.13M | 38.7% | 57d | Personal RM + legacy/major-gift ask | Immediate |
| 95 | **A2. Lapsed Major Donors (Win-back)** | 4,423 | €8.69M | 11.5% | 818d | Personal win-back call, bespoke impact report | Immediate |
| 88 | **A4. Slipping Loyalists (save now)** | 1,087 | €0.21M | 0.3% | 54d | "We miss you" + matching-gift offer before lapse deepens | This quarter |
| 82 | **A3. Lapsed High-Value** | 46,761 | €8.61M | 11.4% | 904d | Segmented win-back series, survey for reason | This quarter |
| 70 | **A6. Recent Light Donors (2nd gift)** | 54,156 | €4.59M | 6.1% | 102d | 2nd-gift journey within 60 days, show impact | Next 60 days |
| 55 | B1. Active Mid-Value | 93,744 | €18.37M | 24.4% | 118d | Regular nurture + annual upgrade ask | Ongoing |
| 45 | A7. New/Recent Micro Donors | 18,887 | €0.33M | 0.4% | 109d | Welcome series, low-friction 2nd ask | Next 60 days |
| 30 | C1. Dormant Mid-Value | 21,916 | €1.57M | 2.1% | 1209d | Low-cost digital reactivation only | Opportunistic |
| 25 | B2. Active Low-Value | 42,016 | €1.14M | 1.5% | 415d | Automated newsletter / annual appeal | Ongoing |
| 5 | C2. Dormant Low-Value (suppress) | 103,279 | €2.70M | 3.6% | 1243d | Suppress from paid campaigns | None |

**Hidden high-potential pool (A2+A3+A4+A6): 106,427 donors, €22.1M (29.3%) historical revenue.**  
This is the actionable "insight": not "there are segments", but *which named pools to contact first, with what action*.

![Hidden potential](hidden_potential.png)
![Outreach priority](outreach_priority.png)

---

## 2) What to do next (prioritized outreach playbook)

1. **Protect A1 Active Major Donors (20.5k, €29.1M, 38.7%)** — immediate. Personal relationship owner, impact report, legacy/major-gift conversation. *KPI: 95% retention, 15% upgrade.*
2. **Win back A2 Lapsed Major Donors (4.4k, €8.7M)** — immediate. Personal call/visit, bespoke impact report, not mass mail. *KPI: 15% reactivation.* (Even 10% = 442 donors, historically €869k.)
3. **Save A4 Slipping Loyalists (1.1k, €0.21M)** — this quarter. Small but cheap to save; last active 2017/2018, multi-year donors. *KPI: 25% saved.*
4. **Reactivate A3 Lapsed High-Value (46.8k, €8.6M)** — this quarter. Segmented win-back (by last gift size/region), ask reason for lapse. *KPI: 10% reactivation.*
5. **Convert A6 Recent Light Donors (54.2k, €4.6M)** — next 60 days. Second-gift journey is the highest-leverage retention move (cohort drop is steepest in year 1). *KPI: 35% second gift.*
6. **Suppress C2 Dormant Low-Value (103k, €2.7M)** — stop paid outreach. Annual low-cost postal only. *KPI: mailing cost reduction.*
7. **Rebuild acquisition** — new donors fell from 76k/yr to 29k/yr. The model shows the base cannot be stabilized by win-back alone.

![Insight dashboard](insight_dashboard.png)

---

## 3) Supporting segmentation (required methods)

### RFM (tie-aware, 10 segments)
- Scoring: percentile-rank with fixed-width bins (handles heavy ties); no "Others" bucket.
- Result confirms concentration: **Champions + Loyal = 36.0% of donors, 71.2% of revenue**. At-risk/dormant pools (At Risk, About to Sleep, Hibernating, Cannot Lose Them) = **€14.6M** historical revenue.

| RFM Segment | N | % Donors | Avg R | Avg F | Avg M (€) | % Revenue |
|---|---:|---:|---:|---:|---:|---:|
| Champions | 85,709 | 21.1% | 52 | 17.3 | 470 | 53.4% |
| Loyal | 60,802 | 14.9% | 231 | 8.5 | 220 | 17.8% |
| About to Sleep | 59,885 | 14.7% | 1290 | 1.6 | 87 | 6.9% |
| Cannot Lose Them | 18,400 | 4.5% | 1046 | 11.8 | 263 | 6.4% |
| At Risk | 41,410 | 10.2% | 1152 | 4.3 | 96 | 5.3% |
| Potential Loyalist | 28,795 | 7.1% | 56 | 1.4 | 114 | 4.4% |
| Need Attention | 28,530 | 7.0% | 306 | 4.0 | 67 | 2.5% |
| Promising | 33,096 | 8.1% | 419 | 1.4 | 56 | 2.4% |
| Hibernating | 42,994 | 10.6% | 1183 | 1.4 | 14 | 0.8% |
| New Donors | 7,113 | 1.7% | 50 | 1.2 | 13 | 0.1% |

### K-Means (winsorized, validated)
- Features: Recency, Frequency, Monetary, Avg_Donation, Active_Years, Merch_Buyer, Sum_Trend, Age, Age_Unknown (winsorized 1/99, RobustScaler).
- k selected by silhouette/CH/DB (k>=3): **k=3** (silhouette 0.550). Bootstrap stability: **ARI 0.985 ± 0.012** (15 resamples).
- Clusters confirm two high-value archetypes: **Major Donors** (3.8%, €24.1M, 32.0%) and **Frequent Engaged** (9.6%, €22.9M, 30.3%, avg 30.7 donations) vs **Mass Market** (86.6%, €28.4M, 37.7%).

| Cluster | N | % Donors | Avg R | Avg F | Avg M (€) | Avg Age | % Revenue |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 Mass Market | 352,285 | 86.6% | 633 | 4.2 | 81 | 70.5 | 37.7% |
| 1 Frequent Engaged | 39,168 | 9.6% | 211 | 30.7 | 584 | 75.9 | 30.3% |
| 2 Major Donors | 15,281 | 3.8% | 461 | 4.4 | 1,577 | 64.6 | 32.0% |

**Model comparison / recommendation:** Use **RFM for operational targeting** (interpretable, maps to actions) and **K-Means to validate archetypes** (confirms major-donor vs frequent-engaged split). The v3 **action layer** is the recommended client-facing output because it directly maps to outreach decisions.

![Validation](rfm_kmeans_validation.png)

---

## 4) Data quality / assumptions

- **Currency assumed EUR** (Austrian postcodes present; not stated in data). *Confirm with client.*
- **Reference date = 2019-12-31** (end of observation window). **27,259** records have LastPaymentDate after 2019-12-31; recency clipped to 0. *Confirm whether these are 2020 payments.*
- **DOB missing 38.2%** (median-imputed 71.8, `Age_Unknown` flag kept). Postcode missing 2.3%.
- **No 2020+ data**; no campaign/cost/channel data — ROI is directional, not causal.
- Recovery/priority values are **historical-value-equivalent**, not forecasts.

---

## 5) Data enrichment recommendations (to make this more actionable)

| Enrichment | Why it matters | Expected lift |
|---|---|---|
| Campaign/channel & cost per contact | Turn priority list into true ROI (net, not gross) | Enables budget allocation |
| 2020+ transactions | Validate lapse vs. return; measure post-2019 mega-gift repeat | Reduces snapshot bias |
| Address/geocode (full postcode) | Local clustering, regional campaign response | Better targeting |
| Wealth/estate indicators (age+region proxies) | Prioritize legacy asks for Frequent Engaged seniors | Higher major-gift yield |
| Email/consent & response history | Distinguishes "can't contact" from "won't give" | Improves win-back precision |

---

## 6) Reproduce

```bash
cd visuals/customer_segmentation
python3 customer_segmentation_analysis_v3.py
```

Outputs: `insight_dashboard.png`, `revenue_volatility.png`, `donor_pipeline.png`, `hidden_potential.png`, `outreach_priority.png`, `rfm_kmeans_validation.png`, `segmentation_results_v3.csv`, `outreach_priority.csv`, `action_segment_summary.csv`, `rfm_summary_v3.csv`, `kmeans_summary_v3.csv`, `insight_log.txt`.

Main script: `customer_segmentation_analysis_v3.py` (v2 preserved as `customer_segmentation_analysis_v2.py`).

---

## 7) Limitations

- Rules for action segments are transparent but heuristic; thresholds (e.g. €1,500 major-donor cutoff, 365-day recency) should be calibrated with the client.
- "Lapsed major donor" uses historical value, not verified wealth/capacity.
- No control group / causal uplift; reactivation rates in KPIs are targets, not predictions.
- K-Means k=2 was statistically similar but not actionable; k=3 chosen for interpretability (documented).
- Future-dated payments (27k) clipped; confirm with data owner.

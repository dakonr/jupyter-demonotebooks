# Presentation Guide — Donor Segmentation (DS4BC FHK)

Suggested length: **15–20 minutes, 11 slides** (about 1.5 minutes each) plus Q&A.
All numbers come from `v4_insight_log.txt` and the README. The images are in this folder.

**Storyline in one sentence:** *Revenue is concentrated and volatile, the donor base leaks after the first year, two segmentation methods agree on who the valuable donors are, and a validated model tells us whom to contact first.*

---

## Slide plan

### Slide 1 — Executive summary (1 min)
**Visual:** `v4_13_executive_summary.png`
**Say:** “I analysed 406,734 donors and €75.3M of gifts from 2015 to 2019 with two required methods, RFM and K-Means, plus a prediction model. Six numbers tell the story.” Walk the six tiles quickly; each one comes back on a later slide.

### Slide 2 — Data and what I fixed (1.5 min)
**Visual:** none (3 bullets), or a screenshot of README §6.
**Say:**
- “The 2015 gift counts are all even numbers, so they are doubled. I halved them. Without this, frequency would be inflated for 225k donors.”
- “Payments dated January and February 2020 are real, so the data was extracted around 13 Feb 2020. I treat those donors as active.”
- “‘New donors’ are partly returning donors, because the data starts in 2015.”

**Why it matters for the grade:** it shows you checked the data instead of trusting it.

### Slide 3 — A few donors carry the revenue (1 min)
**Visual:** `v4_01_concentration.png`
**Insight statements:**
- “The top 5% of donors give 47% of all revenue; the bottom half gives 8%.”
- “1,456 donors (0.36%) with at least €2,500 lifetime giving provide 23% of revenue.”
- “The typical donor gave only €65 in five years.”

### Slide 4 — The revenue rollercoaster (2 min)
**Visual:** `v4_02_revenue_rollercoaster.png`, then `v4_03_band_migration.png`
**Insight statements:**
- “Revenue fell from €20.7M (2016) to €8.4M (2018) and jumped back to €18.9M in 2019.”
- “This is mainly a mid-level donor effect: donors giving €100–1,000 per year went from 44k to 10k and back to 34k.”
- “In 2016→2017 only 26% of that group stayed at their level; 54% dropped to €100 or less.”
- “Mega-gifts matter (106 donors = 14% of revenue) but explain only −€0.4M of the 2016→2017 drop.”

**Careful:** the link to changed ask amounts (average gift €41.9 → €20.6 → €48.1 while gifts per donor stay near 2.2) is a **hypothesis**. Say “this suggests… and should be verified with the fundraising team.”

### Slide 5 — The donor base leaks after year one (2 min)
**Visual:** `v4_04_cohorts_acquisition.png`, then `v4_05_retention_drivers.png`
**Insight statements:**
- “Only about one third of new donors give again in year 2 (37% for the 2016 cohort), then the curve flattens.”
- “Donors with 1 gift in a year return 48% of the time, with 5 gifts 92%.” (Association, not proven cause.)
- “‘New’ is not always new: 44% of 2019’s new donors had given before 2015. Truly first-time donors fell from about 55k to 16k.”
- “Merchandise buyers retain worse (48% vs 63%), so shop buyers are not automatically loyal.”

*Optional backup:* `v4_10_cohort_3d.png` as a 3D view of the same retention data.

### Slide 6 — Method 1: RFM (1.5 min)
**Visual:** `v4_06_rfm_cube_3d.png` (open `v4_rfm_cube_interactive.html` live if possible)
**Say:** “Each donor gets 1–5 scores for recency, frequency and monetary value; each bubble is one of the 125 score cells.”
**Insight statements:**
- “Champions and Loyal are 38% of donors but 73% of revenue.”
- “At Risk and Cannot Lose Them together hold about €9.6M of historical revenue (12.7% of the total) with no recent gift.”

### Slide 7 — Method 2: K-Means (2 min)
**Visual:** `v4_07_kmeans_3d.png` (or `v4_kmeans_3d_interactive.html`), then `v4_08_kmeans_personas.png`
**Insight statements:**
- “Five personas: the Loyal Core is 17% of donors and 50% of revenue; Lapsed Larger Givers are 17% of donors and 27% of revenue; 33% are one-time small givers worth 4%.”
- “The clusters are reproducible: bootstrap ARI 0.94.”

**Be honest about validation (graders like this):** “The silhouette score is highest for k=2 and flat from k=3 to 8, so donor behaviour is a continuum. I chose k=5 because the personas need different actions, not because it is the statistical optimum.”

### Slide 8 — Do the two methods agree? (1 min)
**Visual:** none (small table from README §2/§3).
**Insight statements:**
- “Both find the same two poles: a loyal high-value core and a large lapsed mass.”
- “Agreement is moderate (ARI 0.27, NMI 0.41) because they cut the middle differently.”
- “Recommendation: use RFM to operate campaigns (simple rules) and K-Means to understand value structure.”

### Slide 9 — Where is money at risk? (1.5 min)
**Visual:** `v4_09_value_lifecycle.png`
**Insight statements:**
- “4,459 high-value donors (≥€500 lifetime) are no longer active, €8.8M of historical giving.”
- “2,048 of them (€4.4M) last gave in 2018, the most recoverable group.”
- “Another 43,960 mid-tier donors (€100–499) are inactive, €8.4M historical.”
- “Figures are historical value, not a forecast of what could be recovered.”

### Slide 10 — Whom to contact first (2 min)
**Visual:** `v4_11_model_validation.png`, then `v4_12_priority_map.png`
**Insight statements:**
- “The model predicts who gives next year from the previous three years. Tested on a later year it reaches AUC 0.81.”
- “Contacting the top 20% by predicted value captures 64% of 2019 revenue, versus 52% for a simple ‘gave last year’ rule.”
- “On real payments from January to February 2020 the top-ranked fifth gave at 25% and the bottom fifth at 1.8%.”
- “The gain over the simple rule is real but moderate (AUC 0.81 vs 0.80); the biggest gain is in revenue capture.”

**Careful:** these are prioritisation lists (`v4_priority_*_top5000.csv`), not ROI or uplift. There is no cost or campaign data.

### Slide 11 — Recommendations and limitations (1.5 min)
**Visual:** none (two columns).
**Recommendations (each tied to evidence):**
1. **Fix the year-2 cliff:** build a second-gift journey for new donors (only ~1/3 return).
2. **Protect the €100–1,000 donors:** they drive the swings; avoid sudden changes in ask structure.
3. **Win back first:** the 2,048 high-value donors who last gave in 2018.
4. **Use RFM for operations, K-Means for strategy** and the model to rank contact lists.
5. **Do not push merchandise as a loyalty lever** (merch buyers retain worse).
6. **Collect cost, channel and consent data** to turn the lists into ROI decisions.

**Limitations (say them yourself before you are asked):**
- Currency is assumed to be EUR (amounts look like round asks × 0.75).
- Only sporadic gifts are in the data; regular giving is not.
- No cost, campaign or 2020+ data, so no causal or ROI claims.
- 38% of donors have no usable birth date; age findings cover only the known-age group.
- Thresholds (value tiers, k=5) are analyst choices.

---

## Likely questions and short answers

| Question | Answer |
|---|---|
| Why two methods? | Both are required; RFM is simple to operate, K-Means finds structure from data. They agree on the core and differ on the middle (ARI 0.27). |
| Why k=5? | The silhouette score is flat for k=3–8. I chose 5 for actionability and checked reproducibility (ARI 0.94). |
| Why halve the 2015 counts? | All 2015 counts are even, and halved they match the 2016–2019 distribution. Sensitivity: 10.9% of donors change RFM segment. |
| Are the mega-gifts real? | I did not remove them. They are 14% of revenue; I show results with and without them (“mega” = a year above €10k). They should be confirmed with the data owner. |
| Does a second gift cause loyalty? | Not proven. It is an association; the data has no experiment. |
| How do you know the model is not overfitted? | Trained on 2018, tested on 2019, then checked on real 2020 payments. Features exclude last-payment dates, so no future information leaks in. |
| What is the expected return? | Cannot be stated. There is no cost or response data. The lists are rankings only. |
| Why is “new” not new? | The data starts in 2015; earlier payment dates show returning donors. |

## Delivery tips
- Lead with `v4_13_executive_summary.png` again as your closing slide.
- Open the two interactive 3D files in a browser **before** the talk and rotate them for ~20 seconds each; keep the PNGs as a backup.
- If time is short, skip slides 2 and 8 (state the key points verbally) and keep `v4_10_cohort_3d.png` and `v4_01_concentration.png` as backups.
- Say “associated with” rather than “causes” for retention drivers, and “hypothesis” for the ask-amount explanation.

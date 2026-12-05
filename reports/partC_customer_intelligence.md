# Part C — Customer intelligence: segmentation, anomaly detection, recommendation

**Status (5 Dec 2026):** all five tasks (C1–C5) are complete. Sections 1–2 are verified by `scripts/partC_segmentation.py`; sections 3–5 by `scripts/partC_anomaly_recsys.py`. Every number in this report is printed by one of those scripts, run from the repository root with `set PYTHONPATH=.` and seed 42.

---

## 1. Segmentation

### Inputs and scaling

`data/customers.csv` holds 1,800 customers in five cities (Mumbai 396, Pune 367, Bengaluru 360, Delhi 349, Hyderabad 328). The analysis uses the four behavioural columns the brief names:

| column | mean | std | min | max |
|---|---|---|---|---|
| monthly_orders | 5.4887 | 2.9016 | 1.0000 | 12.8500 |
| avg_order_value_inr | 397.9288 | 143.0040 | 149.8500 | 758.2800 |
| promo_share | 0.2306 | 0.1712 | 0.0000 | 0.6100 |
| late_night_share | 0.1344 | 0.1380 | 0.0000 | 0.5400 |

The columns live on different scales — rupees in the hundreds, shares in tenths — so K-Means, which minimises squared Euclidean distance, would be dominated by `avg_order_value_inr` if the raw values were used. All four are therefore standardised to mean 0 and standard deviation 1 (asserted to `1e-9`), giving a 1,800 × 4 matrix with range −1.7353 to 2.9388. The distance matrix used for every Dunn value is the full 1,800 × 1,800 Euclidean matrix on that standardised space (25.9 MB, symmetric, zero diagonal — asserted); using one fixed matrix means every K is scored on exactly the same distances.

### Choosing K: WCSS and Dunn together

K-Means is fitted with 10 initialisations and seed 42 for K = 2…7.

| K | WCSS | WCSS drop vs K−1 (%) | Dunn | min inter-cluster | max intra-cluster | smallest cluster | largest cluster |
|---|---|---|---|---|---|---|---|
| 2 | 3,587.0425 | — | 0.1740 | 1.0276 | 5.9042 | 842 | 958 |
| **3** | **900.6426** | **74.89** | **0.3342** | **1.0276** | **3.0750** | **338** | **842** |
| 4 | 811.7905 | 9.87 | 0.0108 | 0.0333 | 3.0750 | 338 | 620 |
| 5 | 741.7513 | 8.63 | 0.0138 | 0.0333 | 2.4213 | 296 | 433 |
| 6 | 702.1487 | 5.34 | 0.0282 | 0.0682 | 2.4213 | 235 | 338 |
| 7 | 667.2131 | 4.98 | 0.0282 | 0.0682 | 2.4213 | 171 | 340 |

The Dunn index is computed from its definition, not from a package shortcut: minimum distance between two points in different clusters divided by the maximum distance between two points in the same cluster. It is a ratio of "how far apart are the nearest neighbours in different segments" to "how wide is the widest segment", so it rewards compact, well-separated clusters and punishes overlap.

Both metrics choose **K = 3**, and they fail differently on the alternatives, which is why reading both matters:

- **The elbow says 3.** Going from 2 to 3 clusters removes 74.89% of the within-cluster sum of squares. Every further split removes less than 10% (9.87%, 8.63%, 5.34%, 4.98%): the curve flattens sharply after three.
- **Dunn says 3, and explains why 4 is worse.** At K = 3 the index is 0.3342, more than double K = 2 (0.1740). At K = 4 it collapses to 0.0108 — not because the clusters get wider (`max intra` stays 3.0750) but because the minimum distance between clusters falls from 1.0276 to 0.0333. The extra split is slicing a dense, continuous region, so two clusters end up almost touching and the segmentation stops separating anything meaningful. WCSS alone would have kept rewarding that split with a 9.87% drop; Dunn exposes it as an artefact.

K = 3 is also the number of behavioural segments the synthetic data was built from, which is a useful confirmation rather than the reason for the choice — the rule (highest Dunn, provided it is also the elbow) was fixed before the values were read, and the script asserts both conditions.

### Segment profiles and actions

Means below are on the **unscaled** columns, so they read as the numbers a marketing team uses.

| segment_id | name | customers | share (%) | monthly_orders | avg_order_value_inr | promo_share | late_night_share |
|---|---|---|---|---|---|---|---|
| 0 | Late-night premium | 338 | 18.778 | 5.076 | 647.268 | 0.150 | 0.402 |
| 1 | Value-seeking occasional | 842 | 46.778 | 3.063 | 280.618 | 0.101 | 0.054 |
| 2 | Promo-driven regulars | 620 | 34.444 | 9.008 | 421.314 | 0.451 | 0.097 |

Base average: 5.489 orders, INR 397.93 basket, 0.231 promo share, 0.134 late-night share.

- **Late-night premium (338 customers, 18.8%)** — basket INR 647.27, 63% above the base average; late-night share 0.402, three times the base; below-average order frequency (5.08) and below-average promo use (0.150). They are not bargain hunters: they order less often, later, and spend more per order.
  *Action:* reserve late-night delivery slots and a dedicated late menu for this group. With the highest basket value in the base, protecting supply after 23:00 earns more than discounting them.
- **Value-seeking occasional (842 customers, 46.8%)** — the largest segment; 3.06 orders a month, INR 280.62 basket (29.5% below base), 0.101 promo share, 0.054 late-night share. Low frequency on low-value baskets.
  *Action:* a win-back nudge with a minimum-order-threshold offer (for example 15% off above their own basket size). Price, not assortment, is what limits this group, and a threshold offer protects margin on the small baskets.
- **Promo-driven regulars (620 customers, 34.4%)** — 9.01 orders a month (1.6× base), promo share 0.451 (double the base), basket INR 421.31, late-night share 0.097. They are the engine of order volume and the largest discount bill at the same time.
  *Action:* move them from blanket promo codes to a points/loyalty tier. Capping the discount rate protects margin while keeping the frequency that makes them valuable.

Two honest caveats. K-Means finds convex, roughly equal-variance clusters, so a segment boundary here is a decision aid, not a fact about a customer; and the largest segment is 46.8% of the base, so "value-seeking occasional" is a broad label covering a wide range of low-activity customers rather than a tight persona. `experiments/partC_customer_segments.csv` stores `customer_id → segment_id → segment_name` for reuse.

## 2. PCA on the four standardised features

PCA is fitted on the same 1,800 × 4 standardised matrix.

| component | eigenvalue | explained variance ratio | cumulative |
|---|---|---|---|
| PC1 | 2.1376 | 0.5341 | 0.5341 |
| PC2 | 1.6192 | 0.4046 | 0.9387 |
| PC3 | 0.1349 | 0.0337 | 0.9724 |
| PC4 | 0.1105 | 0.0276 | 1.0000 |

The four ratios sum to 1.000000000000 (asserted within `1e-6`). **Three components are needed for 95% variance** — PC3 pushes the cumulative share to 0.9724 — which on four inputs is a weak reduction, so PCA's real value here is the 2-D picture, not compression. The first two components already carry 93.87%.

Loadings show what the components mean:

| feature | PC1 | PC2 |
|---|---|---|
| monthly_orders | 0.5505 | −0.4175 |
| avg_order_value_inr | 0.5507 | 0.4267 |
| promo_share | 0.4816 | −0.5205 |
| late_night_share | 0.4021 | 0.6105 |

PC1 loads positively on all four columns, so it is a general **engagement** axis: order often, spend more, use promos, order late. PC2 separates the *style* of engagement — positive on basket value and late-night share, negative on order frequency and promo use — so high PC2 is "expensive late-night orders", low PC2 is "frequent discounted orders".

2-D PCA coordinates of each cluster centroid:

| segment_id | name | PC1 | PC2 |
|---|---|---|---|
| 0 | Late-night premium | 1.4340 | 2.2305 |
| 1 | Value-seeking occasional | −1.5106 | 0.0398 |
| 2 | Promo-driven regulars | 1.2697 | −1.2700 |

The picture matches the profiles: the occasional segment sits far left (low engagement, near-zero style), while the other two sit at similar engagement (+1.3 to +1.4) but opposite styles — one up at PC2 +2.23 (premium, late), one down at PC2 −1.27 (promo-heavy). That is exactly the distinction WCSS cannot express and Dunn penalised at K = 4.

**Limitation (two sentences).** PCA maximises variance, not cluster separation: the two high-engagement segments differ mainly along PC2, which explains only 40.5% of variance, so a 2-D plot can make well-separated segments look closer than they are. And because PC1 mixes four correlated behaviours with the same sign, two customers with opposite habits (many cheap promo orders versus few expensive late orders) can receive similar PC1 scores, so the projection is not a substitute for the per-segment profile table.

---

## 3. Anomaly detection: three methods against injected truth

An abnormal basket is a property of the order, not of a model split, so this section uses the **cleaned orders from both splits together**: 11,960 rows after removing 400 exact duplicates and the impossible values (`items = 0`, negative distance), with 0 duplicate `order_id`s. Three numeric columns had missing cells and were filled with the median of that combined set — the brief's rule for this task — because the point is to describe baskets, not to protect a test set:

| column | missing cells | median used |
|---|---|---|
| items | 0 | 4 |
| order_value_inr | 0 | 710.00 |
| distance_km | 479 | 3.5500 |
| prep_time_min | 360 | 18.2000 |
| rider_load | 359 | 2.0000 |

`data/anomaly_truth.csv` lists the 120 injected abnormal baskets, i.e. **1.0033%** of 11,960 rows. Every truth id is present in the cleaned orders (asserted), and the truth is used only to score the detectors.

| method | flagged | TP | FP | FN | precision | recall | F1 |
|---|---|---|---|---|---|---|---|
| z-score, abs(z) > 3 on order_value_inr | 120 | 120 | 0 | 0 | 1.000000 | 1.000000 | 1.000000 |
| IQR, 1.5 × fences on order_value_inr | 156 | 120 | 36 | 0 | 0.769231 | 1.000000 | 0.869565 |
| Isolation Forest, contamination 0.01 | 120 | 117 | 3 | 3 | 0.975000 | 0.975000 | 0.975000 |

Definitions used: z-score with the combined-set mean INR 1,019.2278 and standard deviation INR 2,721.4851 (sample, `ddof=1`); IQR fences from Q1 = INR 405, Q3 = INR 1,064, IQR = INR 659, giving [−583.50, 2,052.50]. The lower fence is negative and therefore inert — order values cannot go below zero — so both value rules are effectively one-sided. Isolation Forest uses 100 trees, seed 42, on `items, order_value_inr, distance_km, prep_time_min, rider_load`.

Three things are worth reading off this table rather than trusting the winner:

1. **The z-score row is suspiciously clean.** It flags exactly as many rows as the truth file contains, with zero false positives. That is not evidence of a superior method; it is evidence of how the anomalies were injected (extreme basket values). A detector whose flagged count equals the injection count to the row should be treated as “consistent with the generator”, not validated in general.
2. **The IQR rule pays for its lower fence position.** All 120 anomalies are above the upper fence, and 36 ordinary high-value orders are caught with them, because the upper fence (INR 2,052.50) sits far below the z-score boundary (mean + 3 sd ≈ INR 9,183.68).
3. **Isolation Forest is the only method that can miss.** It uses five features and therefore also looks at item counts, distance, prep time and rider load, which makes it the only one of the three that can flag a normal-looking basket as odd — and the only one that can miss a pure value outlier (3 misses).

## 4. Sensitivity to contamination and the limits of the value rules

| contamination | flagged | TP | FP | FN | precision | recall | F1 |
|---|---|---|---|---|---|---|---|
| 0.005 | 60 | 60 | 0 | 60 | 1.000000 | 0.500000 | 0.666667 |
| 0.010 | 120 | 117 | 3 | 3 | 0.975000 | 0.975000 | 0.975000 |
| 0.020 | 240 | 120 | 120 | 0 | 0.500000 | 1.000000 | 0.666667 |

The contamination parameter sets the flag budget, not the detection ability: at 0.005 the forest is forced to stop after 60 rows and misses half the truth (recall 0.500000); at 0.02 it flags 240 rows and buys the last 3 true positives with 120 false alarms (precision 0.500000). Only the 0.01 setting matches the actual 1.0033% base rate, and the F1 peak there is a consequence of that match, not proof that 0.01 is the “right” contamination for future data.

Skewness of `order_value_inr` on the cleaned orders is **10.4566** (Part A reported 10.58 on the training split; the difference comes from pooling splits and imputing medians). That is the condition under which a z-score rule is fragile: the mean and standard deviation are themselves computed from the extremes the rule is trying to find.

**Deployment recommendation (97 words).** Deploy the z-score rule: on this table it reaches F1 1.000000 at no training cost, beating IQR (0.869565) and Isolation Forest (0.975000). But the condition where z-score fails is present here: `order_value_inr` has skewness 10.4566, so the mean (INR 1,019.23) and standard deviation (INR 2,721.49) are set by the 120 extremes themselves. At 1.0033% contamination it still separates cleanly; at a higher abnormal share the inflated standard deviation would push true anomalies below three sigma and recall would drop silently. Treat F1 1.000000 as a property of this injection, not of the method.

## 5. Item-based collaborative filtering

`data/interactions.csv` holds 19,694 ratings from 2,996 users on 80 restaurants. The user-item matrix has 2,996 × 80 = 239,680 cells, so density is **0.082168** and **sparsity 0.917832**: 91.78% of the matrix is empty. Ratings are dominated by 2s (8,464), then 3s (3,797), 4s (3,614), 5s (2,803) and 1s (1,016).

**Protocol.** 20% of ratings (3,939) are held out at random with seed 42, leaving 15,755 training ratings; the two index sets are asserted disjoint. Similarities and user means for both RMSE values are fitted on the training 80% only. The hold-out contains 10 ratings whose user has no training rating at all (5 of 2,996 users lost every rating to the hold-out), and those fall back to the global training mean of **2.938432**.

**Prediction rule** (implemented as the brief states it): for user *u* and restaurant *i*, take the restaurants *u* rated in training with a **positive** cosine similarity to *i*, keep at most the 10 highest-similarity ones (ties → smaller `restaurant_id`), and predict

`u_mean + Σ(sim × u_centred_rating) / Σ|sim|`.

If there is no positive-similarity neighbour the prediction is `u_mean`; if *u* has no training rating it is the global training mean. The similarity matrix is the cosine similarity between restaurant columns of the user-centred training matrix, with unrated cells left at 0 — exactly as specified.

| predictor | RMSE |
|---|---|
| global training mean | 1.175105 |
| item-based CF | **1.005450** |

The item-based predictor lowers RMSE by **0.169655 (14.4%)**, and its value (1.005450) sits inside the brief's 0.85–1.05 reference band. The reason is sparsity working in the model's favour rather than against it: with 91.78% of cells empty, the global mean cannot distinguish a harsh user from a generous one, while 15,755 training ratings are still enough to compute cosine similarities between 80 restaurant columns. User-centring removes the “everyone rates this restaurant low” effect, so the remaining signal is about *relative* preference — which is what the neighbourhood average borrows.

**Final top-5 lists, refitted on all 19,694 ratings.** Held-out ratings are now known, so every restaurant the user rated anywhere is excluded from the candidates. Ordering is by predicted rating after rounding to 6 decimals, ties broken by smaller `restaurant_id`.

| user_id | rank | restaurant_id | predicted_rating |
|---|---|---|---|
| 1 | 1 | 71 | 2.469076 |
| 1 | 2 | 58 | 2.343936 |
| 1 | 3 | 56 | 2.288605 |
| 1 | 4 | 46 | 2.282392 |
| 1 | 5 | 6 | 2.278685 |
| 2 | 1 | 42 | 4.781524 |
| 2 | 2 | 68 | 4.723649 |
| 2 | 3 | 10 | 4.698831 |
| 2 | 4 | 8 | 4.680101 |
| 2 | 5 | 59 | 4.644614 |
| 3 | 1 | 1 | 4.000000 |
| 3 | 2 | 11 | 4.000000 |
| 3 | 3 | 12 | 4.000000 |
| 3 | 4 | 13 | 4.000000 |
| 3 | 5 | 14 | 4.000000 |

All ids match the brief's reference lists. Two details are worth explaining rather than presenting as magic:

- **User 1 rates everything 2** (seven ratings, mean 2.142857, one 3). Their top-5 predictions are therefore all low (2.28–2.47): the model is not saying “these restaurants are bad”, it is saying “this user will probably rate them near their own harsh mean”. That is correct behaviour and a reminder that predicted ratings are relative to the user.
- **User 3's five predictions are all exactly 4.000000, and the brief's reference calls this “user mean 4.0” — but the actual user mean is 2.666667** (ratings 2, 4, 2). The mechanism is the single-neighbour case: for each of restaurants 1, 11, 12, 13 and 14 the only restaurant user 3 rated with positive similarity is restaurant 28 (rated 4, centred +1.333333), e.g. similarities 0.0742, 0.0319, 0.0360, 0.0338, 0.0263 against negative or zero similarities for restaurants 2 and 39. With one neighbour the formula reduces to `u_mean + centred_rating`, because the similarity cancels in numerator and denominator: `2.666667 + 1.333333 = 4.000000`. So the value 4.0 is the neighbour's rating, not the user mean; the lists and values still match the reference, but the label in the brief is inaccurate and the code is what produced the numbers.

Caveats: this recommender has no popularity or recency signal, it cannot place a restaurant that received no ratings at all (80 of 80 have some), and a user with no training ratings gets the same global-mean prediction for every candidate — the cold-start hole is visible in the 10 fallback rows above.

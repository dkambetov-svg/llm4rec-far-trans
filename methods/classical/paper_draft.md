# Draft sections · Data, classical baselines, coverage, limitations

Draft prepared by an AI agent from the recorded runs. Ruslan Myagdeev has to verify the numbers and rewrite the text in his own words before it goes into the team PDF. `TBD` marks results that do not exist yet. Sources: [journal](../../results/classical/README.md), [May table](../../results/MAY.md), [L](../../results/classical/may_L_v1.md), [checks](../../results/classical/checks_2026-12-15.md).

## Data and protocol

We use FAR-Trans [1], a public dataset of retail investment transactions with 228,913 Buy and 159,135 Sell rows, asset and customer metadata, and daily closing prices. For every cutoff date *t* the model input contains only records dated strictly before *t*. An asset is eligible if its metadata and at least one positive closing price were known before *t*. We drop exact duplicate rows and the 38,019 rows with negative transaction IDs, which are reconstructed initial positions rather than observed trades.

The target of a user is the set of distinct eligible assets bought in [*t*, *t* + 60 days). Repeat purchases count. The primary metric is mean binary nDCG@10 over all users, with a score of zero when the target set is empty. The ideal DCG uses all targets, including those outside the candidate pool, so retrieval losses remain visible.

**Table 1. Development slices.** Training cohorts contain every user with a known profile and a purchase in the three months before *t*. May and July contain 300 hashed users each, after excluding the official list and a teaching sample.

| Slice | Cutoff | Users | With targets | Eligible assets | Target pairs | Repeat pairs |
|---|---|---:|---:|---:|---:|---:|
| train1 | 2020-07-01 | 3395 | 1319 | 724 | 2999 | 2279 |
| train2 | 2020-09-01 | 2428 | 1312 | 732 | 3323 | 2452 |
| train3 | 2020-11-01 | 2727 | 1312 | 739 | 4163 | 2658 |
| train4 | 2021-01-01 | 3372 | 1577 | 746 | 4149 | 2940 |
| train5 | 2021-03-02 | 2966 | 1717 | 757 | 4905 | 3092 |
| May | 2021-05-01 | 300 | 89 | 764 | 201 | 117 |
| July | 2021-07-01 | 300 | TBD | 774 | TBD | TBD |

The official GSB cohort has 433 users, the cutoff 2021-09-01 and 785 eligible assets. Its selection rule requires at least three distinct eligible purchases inside the evaluation window, so no official user has an empty target set. Official and development scores are therefore not comparable and we never place them in one column.

## Candidate pool and classical methods

All rerankers receive the same ordered pool P2 of 50 assets. It starts with up to 20 previously bought assets, ordered by the sum of 2^(−age/30) over past purchases, where age is in days. Content-based neighbours fill the remaining places. P2 was selected on May among three pools by the nDCG@10 of its first ten items.

We report the four baselines supplied with the course (popularity, CBF, latest buy, latest buy or sell) and one learned control, L. L is a LightGBM LambdaRank model [2, 3] with 22 features describing recency, frequency, regularity of past purchases and background popularity. It was trained on 6,390 user-date groups from train1 to train5, with 100 trees, fixed parameters and no search. Groups whose 50 labels were all equal carry no ranking signal and were skipped in training only. The rule "use L if it is strictly better than the P2 order on May" was written down before training.

**Table 2. May, 300 users, 89 with targets.** Development results.

| Method | Candidates | nDCG@10, all | nDCG@10, with targets |
|---|---|---:|---:|
| Popularity | full catalogue | 0.0958 | 0.3228 |
| CBF | full catalogue | 0.1156 | 0.3898 |
| Latest buy | full catalogue | 0.1714 | 0.5776 |
| Latest buy or sell | full catalogue | 0.1721 | 0.5801 |
| P2 order (C) | P2 | 0.1719 | 0.5795 |
| P2 sorted by last purchase date | P2 | 0.1683 | 0.5673 |
| P2 sorted by number of purchases | P2 | 0.1563 | 0.5268 |
| L | P2 | 0.1735 | 0.5848 |

L exceeds the P2 order by 0.0016. A paired bootstrap over users gives a 95% interval of [−0.0061, 0.0094], and the sign of the difference changes when the single most influential user is removed. May alone does not show that L is better. As a separate check we trained the same configuration on train1 to train4 and scored it on train5. There the gain was 0.0096 (0.3369 against 0.3273, 2,966 users), with an interval of [0.0067, 0.0125]. The intervals describe user sampling only.

## Coverage: what reranking cannot fix

**Table 3. Target pairs inside the pool P2.**

| Slice | Repeat targets in pool | New targets in pool | nDCG@10 ceiling, all users | P2 order, all users |
|---|---:|---:|---:|---:|
| train5 | 2993 / 3092 (96.8%) | 346 / 1813 (19.1%) | 0.4425 | 0.3273 |
| May | 117 / 117 (100%) | 14 / 84 (16.7%) | 0.2244 | 0.1719 |

P2 recovers almost every repeat purchase and few new ones. On May, 70 of 201 target pairs are outside the pool and all 70 are assets the user had not bought before. No reranker, classical or LLM-based, can return them. The first ten places already contain 124 of the 131 covered pairs, so reranking on May can mostly move hits within the Top-10.

The fill rule matters. In a diagnostic made after May had been seen, we kept the purchased prefix and replaced the content-based tail with the assets bought by most users in the previous 30 days. The ceiling rose from 0.2244 to 0.2762 on May and from 0.4425 to 0.5477 on train5. The unranked Top-10 rose from 0.1719 to 0.1765 and from 0.3273 to 0.3433. We kept P2 as the registered pool and report this only as an observed limitation of our retrieval stage.

## Limitations of the sample

- Only 89 of 300 May users have targets. Differences between methods rest on a few dozen users.
- The development cohorts include inactive users, while the official cohort is conditioned on future activity. On the 638 train5 users with at least three targets, latest buy scored 0.5725, L 0.5691 and the P2 order 0.5608. The L to latest buy difference was not distinguishable from zero. A method built on P2 may therefore lose to latest buy on the official users.
- The same customer can appear at several training dates, so groups are not independent.
- May and July exclude users known to belong to later cohorts. This may shift the sample, although membership was never a feature.
- L uses sales and aggregates over all customers that the LLM prompt does not contain. A difference between L and the LLM mixes the method with its information. Control with matched information: TBD.
- nDCG measures agreement with later purchases. It says nothing about returns or suitability.

## Results still missing

| Table | Needed |
|---|---|
| July | all registered methods, after the team freezes the list |
| Official | four baselines, L, the team method and the supplied Ranker, from the official evaluator |

## References

1. J. Sanz-Cruzado et al. FAR-Trans: An Investment Dataset for Financial Asset Recommendation. arXiv:2407.08692, 2024.
2. C. J. C. Burges. From RankNet to LambdaRank to LambdaMART: An Overview. Microsoft Research, MSR-TR-2010-82, 2010.
3. G. Ke et al. LightGBM: A Highly Efficient Gradient Boosting Decision Tree. NeurIPS, 2017.

# Separating Long-Term and Short-Term Purchase History in an LLM Ranker on FAR-Trans: Main Comparison, Ablation and Failure Analysis

**Student:** Ruslan Myagdeev | **Team:** Miagdeev Ruslan, Alektorov Gleb, Kambetov David
**Email:** rmmyagdeev@edu.hse.ru | **Date:** 2026-12-02
**Assignment:** Test Your Project Idea (HW3, Week 9)
**Repository:** https://github.com/dkambetov-svg/llm4rec-far-trans, branch `ruslan-myagdeev/hw3-ablation-failure-analysis` | **Inference commit:** `e65a8a1` (Kaggle runs) | **Analysis commits:** `164a470`, `8352b79`, `f363ee7`, `46dace6`; **evidence (saved outputs):** `6692095`; the report is committed on the same branch

**Abstract** — I test whether labelling a customer's purchase history as long-term versus short-term helps an LLM rank financial assets. Qwen3-1.7B reranks, zero-shot, 50 fixed content-based (CBF) candidates for 100 FAR-Trans development users, comparing a mixed prompt, a split prompt and a 90-day-window ablation, plus a failure analysis and a post-hoc repair check. On these users the split prompt changed nDCG@10 from 0.0201 to 0.0231 relative to the mixed prompt, a difference caused by one user (sign test p = 1.0000). In this development sample, the main obstacle is not prompt structure but all-or-nothing validation: 22–33 of 100 responses fall back, often because the model copies non-candidate assets from the user's own history.

**Index Terms** — LLM reranking, financial asset recommendation, FAR-Trans, failure analysis, nDCG

*Sources.* Paths are relative to `project/far-trans-llm/` (the run outputs and analysis results used here are committed on this branch). **M**, **S**, **W2** = `outputs/kaggle/hw8_mixed`, `hw8_split`, `hw8_split_window_v2`. HW3 numbers come from three read-only scripts in `hw3_checks/` and their outputs in `outputs/hw3_checks/`: `hw3_main_table.py` → `main_table.json`, `hw3_failure_analysis.py` → `failure_analysis.json`, `hw3_repair_sensitivity.py` → `repair_sensitivity.json`.

## 1 Introduction

**Problem.** *Does explicitly separating long-term user preferences from short-term purchase interests improve nDCG@10 of an LLM ranker of financial assets, compared with an unseparated purchase history, given identical historical transactions, asset metadata and candidate sets on FAR-Trans?* **The LLM is used only as a Ranker: it reorders 50 fixed CBF candidates and cannot add assets.** HW3 asks whether the HW8 observation survives an independent re-evaluation, a one-component ablation and a failure analysis.

**Motivation.** Investors both repeat purchases and follow recent interests, so a labelled history might help the model. If an observed gain is instead driven by one user or by invalid outputs, I need to know before building the final project on it.

**Concrete example.** User 6B15913A38A56CB253E0 bought GRF000045002 in the evaluation window and never before the cutoff. It is candidate #39 of 50 in every prompt. The split prompt ranks it 9th; the mixed and window prompts do not put it in the top 10 (`failure_analysis.json`, `focus_user`).

**Contributions.**
- An independent re-evaluation of the three saved runs (ground truth rebuilt from `transactions.csv`, 0 mismatches) with paired sign tests, plus an ablation of the short-term block analysed per user.
- A failure analysis showing that the all-or-nothing validator, not the history format, dominates the outcome, with a post-hoc within-candidate repair as a sensitivity check.

## 2 Related Work

FAR-Trans [1] is the investment dataset of customers, transactions and assets; I use its four CSV files from the official archive [2]. LLMRank [3] ranks retrieved candidates zero-shot with an LLM conditioned on the interaction history; the course ranker that I extend adapts its recency prompting without in-context examples. The ranker model is Qwen3-1.7B [4].

**Alternatives considered.**
- *Encoder route* — rejected: the question is how the ranker reads history, not how assets are represented.
- *Larger development sample* — not used: the 100-user HW2 setup must stay identical to HW8 for the comparison; it is my next step (§5).

## 3 Method

**Pipeline.** (1) The course starter selects 100 warm users and 50 CBF candidates per user → (2) the prompt is built in one of three variants → (3) Qwen3-1.7B generates a ranking (greedy, thinking off, max 512 new tokens) → (4) the output must be a JSON list of ten unique candidate ISINs (`ranker.py:177-206`) → (5) any invalid output falls back to the first ten candidates in CBF order (`ranker.py:277`) → (6) binary nDCG@10 (`starter.py:60-66`).

**Prompt variants** (same profile, candidates and output instruction; they differ only in the history block and the instruction sentence that describes it, `ranker.py:93-174`):

| Variant (method) | History shown |
|---|---|
| mixed (`llmrank`) | Buy counts per asset + last 15 Buy events + most recent Buy, unlabelled |
| split, last_k (`llmrank_split`) | the same facts regrouped into `long_term_preferences` and `short_term_interest` |
| split, window (`llmrank_split_window`), **ablation** | short-term block = Buy events of the last 90 days instead of the last 15 events |

**Matched control.** `candidate_order_first10`, the first ten CBF candidates in their initial order, is what every fallback returns; candidates and their order are fixed across runs.

**Provenance.** All LLM outputs analysed here come from the full-cohort Qwen3-1.7B inference runs that I executed on Kaggle for this project at commit `e65a8a1`; raw responses, manifests and hashes are saved. HW3 re-evaluates them independently and adds the ablation analysis, failure analysis and repair sensitivity.

**Configuration** (`runtime` in M/S/W2 `run_manifest.json`, printed by `hw3_main_table.py`): `Qwen/Qwen3-1.7B` at revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` (resolved = requested); torch 2.11.0+cu130, transformers 4.57.6; device cuda, `torch.bfloat16`; `do_sample` false, `thinking` false; `PYTHONHASHSEED` "0"; `--on-invalid fallback`. GPU: Kaggle Tesla T4 (my notebook output, as in A08; the manifest records only "cuda"). **Runtime scope:** generation time is the sum of `response.seconds` over the 95 new calls per run (5 cache hits reuse identical prompts); model load and preparation time are not recorded. The HW3 scripts run on my local CPU (Python 3.10.4) and only read saved files.

## 4 Experiments

**Setup — DEVELOPMENT results on the HW2 teaching setup, not official benchmark scores.** 100 deterministic warm users, cutoff 2021-06-01 (exclusive), 30-day window to 2021-07-01, repeat purchases allowed, 767 eligible assets. 11 users have future purchases (18 user–asset pairs). Users without future purchases count as 0 in the all-user mean.

**Table 1. Main comparison** (recomputed from each run's `predictions.csv`; `main_table.json`, field `table`).

| Method | Users | Users w/ future purchases | nDCG@10 all | nDCG@10 nonempty | Generation runtime | Invalid→fallback |
|---|---:|---:|---:|---:|---:|---:|
| Popularity | 100 | 11 | 0.0286 | 0.2599 | n/a | n/a |
| CBF | 100 | 11 | 0.0201 | 0.1827 | n/a | n/a |
| Latest buy | 100 | 11 | 0.0277 | 0.2520 | n/a | n/a |
| Latest buy or sell | 100 | 11 | 0.0271 | 0.2464 | n/a | n/a |
| candidate_order_first10 (control) | 100 | 11 | 0.0201 | 0.1827 | n/a | n/a |
| llmrank (mixed) | 100 | 11 | 0.0201 | 0.1827 | 2194.4 s | 22→22 |
| llmrank_split (last_k) | 100 | 11 | 0.0231 | 0.2101 | 2215.8 s | 33→33 |
| llmrank_split_window (ablation) | 100 | 11 | 0.0201 | 0.1827 | 2013.0 s | 27→27 |

Cutoff, end date, user list and order, candidate count and data SHA256 are identical across `hw8_baselines/protocol.json` and the three manifests; the 50 candidates and their order (read from the logged prompts) are identical in all runs for 100/100 users. Full hashes of `protocol.json` (`protocol_hash` 50efd4ae…) and every `predictions.csv` are saved in `main_table.json`, field `hashes`.

**Paired comparison** over the 11 users (exact two-sided sign test over non-tied users, p = min(1, 2·Σ_{i≤k} C(n,i)/2^n), n = higher + lower, k = min(higher, lower); `main_table.json`, `paired`):

| A vs B | higher / equal / lower | p | differing user |
|---|---|---:|---|
| split vs mixed | 1 / 10 / 0 | 1.0000 | 6B1591: 0.3010 vs 0.0000 |
| window vs split | 0 / 10 / 1 | 1.0000 | 6B1591: 0.0000 vs 0.3010 |
| split vs candidate order | 1 / 10 / 0 | 1.0000 | 6B1591: 0.3010 vs 0.0000 |

No LLM variant beats Popularity or Latest buy. The split gain over mixed and over its own control is one user.

### 4.1 Ablation: the short-term block

*What it tests.* One component changes: the short-term block shows Buy events of the last 90 days instead of the last 15 Buy events; model, candidates, instruction and long-term counts are fixed. *Result:* nDCG@10 returns to 0.0201 (Table 1) because 6B1591 loses its hit; invalid outputs fall from 33 to 27.

*My hypothesis, written before the window run:* "a window reflects short-term interest better, but longer prompts for active users may increase invalid outputs." The premise was contradicted: per user, the window block was **shorter** than last_k for 76 users, equal for 22 and longer for only 2; it was empty for 44 (`failure_analysis.json`, `ablation`). Prompt input tokens changed by a median of −43 (range −459 to +277).

| Run | Invalid by input-token tercile (low / mid / high) | Validity split→window, users whose block got shorter |
|---|---|---|
| split | 0/34, 12/33, 21/33 | — |
| window | 1/34, 8/33, 18/33 | 45 valid→valid, 7 invalid→valid, 23 invalid→invalid, 1 valid→invalid |

Within each run, longer prompts go with more invalid outputs. This is a correlation only: active users have both longer prompts and more history assets that the model can copy (§5).

### 4.2 Repair sensitivity (post hoc)

The validator discards a whole response if one ISIN is wrong. As a sensitivity check I applied one deterministic rule to every saved `raw_response`: extract ISINs in order, drop non-candidates, drop duplicates (keep the first), pad to ten with the original candidate order. Valid responses are unchanged (asserted); no non-candidate enters any top-10.

**Table 2. Original vs repaired within the fixed candidates** (`repair_sensitivity.json`, `part_b_fixed_candidates`).

| Run | Repaired / still candidate order | nDCG@10 all: original → repaired | nDCG@10 nonempty: original → repaired | Changed users among the 11 |
|---|---|---|---|---|
| mixed | 22 / 0 | 0.0201 → 0.0205 | 0.1827 → 0.1861 | 94A16D ↑, 6FA5BF ↑, 5087D2 ↓ |
| split | 32 / 1 | 0.0231 → 0.0283 | 0.2101 → 0.2570 | 94A16D ↑, 6FA5BF ↑, 5087D2 ↑ |
| window | 27 / 0 | 0.0201 → 0.0305 | 0.1827 → 0.2770 | 94A16D ↑, 6FA5BF ↑, 5087D2 ↑ |

After repair, split vs mixed is 2 / 8 / 1 (p = 1.0000), window vs split 2 / 8 / 1 (p = 1.0000), split vs candidate order 4 / 7 / 0 (p = 0.1250). Repaired window (0.0305) is numerically above Popularity (0.0286), but this is post hoc and I ran no paired test against Popularity. An exploratory variant that also keeps the model's non-candidate history picks (not comparable: it expands the candidate set) gives 0.0224 / 0.0281 / 0.0302 (`part_c_exploratory`).

### 4.3 Verification

**Checked personally by me.**
- Hand nDCG for 5087D23F907F90F3DDD1 (truth {GRS003003035}, IDCG = 1): fallback list hit at rank 10 → 1/log2(11) = 1/3.4594 = 0.2891, equal to `S/per_user.json`; after repair hit at rank 2 → 1/log2(3) = 1/1.5850 = 0.6309, equal to `repair_sensitivity.json`.
- Popularity means: the 11 per-user values (`M/per_user.json`) sum to 2.85899; /11 = 0.2599 and /100 = 0.0286, equal to `M/metrics.json`.
- I read the raw response of 5087D2 and confirmed that GRS003003035 is at position 4 (§5).

**Checked by AI-written scripts (I ran them and read the output).**
- Independent recomputation: 0 mismatches over 18 method/run combinations (4 cells each) against `metrics.json` at 4 decimals.
- Ground truth rebuilt from `transactions.csv` equals `starter.load_data` for 100/100 users; eligible assets equal the protocol (767).
- Identical candidates and order across runs (100/100); baseline rankings identical in all runs.
- 43 unit tests OK locally (`python -m unittest discover`, `PYTHONHASHSEED=0`); local data SHA256 equal to every manifest.

## 5 Discussion

**Failure analysis** (`failure_analysis.json`). Invalid outputs, from `run_manifest.json` `failures` (count = `raw_invalid_count` in every run):

| Run | Outside candidate set | Duplicate ISINs | Not exactly ten | Invalid among the 11 | Returned ISINs in outside-set responses: candidate / own history, not candidate / not in dataset |
|---|---:|---:|---:|---:|---|
| mixed | 19 | 2 | 1 | 8 | 130 / 55 (28.9%) / 5 |
| split | 22 | 9 | 2 | 9 | 146 / 66 (30.0%) / 8 |
| window | 18 | 9 | 0 | 9 | 107 / 69 (38.3%) / 4 |

Every history ISIN that the model returned (55/55, 66/66, 69/69) appears in that user's history block of the prompt, and no response contained a dataset asset that was neither a candidate nor in the history. **Coverage:** only 6 of the 18 future pairs (6 of 11 users) are among the 50 candidates; a perfect reranker of these candidates would reach 0.0492 (all users), above Latest buy (0.0277). 12 of the 18 pairs are repeat purchases; Latest buy hits 9 pairs, 4 of them outside the candidates. **Changes nothing:** among valid responses the model returned exactly the CBF top-10 for 1/78 (mixed), 14/67 (split) and 15/73 (window) users, and an alphabetically sorted list for 12, 15 and 15. Among the 11 users only one valid response moved a hit (6B1591 under split). The three window parse repairs were identical alphabetical lists wrapped in a ```` ```json ```` code fence.

**Failure case.** User 5087D23F907F90F3DDD1, split run (`S/final_responses.jsonl`):

```
"error": "ValueError: ISIN outside candidate set"
raw: ["GRS314003005", "GRS014003032", "GRS323003012", "GRS003003035", "GRS372003004",
      "GRS405003005", "GRS398003004", "GRS398161000", "GRS406003004", "GRS234003002"]
```

The true future purchase GRS003003035 is at position 4. *Root cause:* 3 of the 10 ISINs are assets from the user's own history that are not candidates (`failure_analysis.json`, per-response counts: 7 candidate, 3 history); the prompt shows them, the model copies them, and the all-or-nothing validator then replaces the whole answer with the CBF order, where the hit is at rank 10 (0.2891). *Fix:* within-candidate repair (§4.2). *Verification:* the hit moves to rank 2, nDCG 0.6309, which I computed by hand.

**My hypotheses, written before the analysis.**
1. *Coverage explains why no LLM beats Latest buy* — partly supported: 5 of 11 users have no future purchase among the candidates, but the oracle (0.0492) exceeds Latest buy, so fallbacks and unchanged lists explain the rest.
2. *Invalid outputs are copied history assets, i.e. a coverage problem* — the copying is confirmed, but my coverage guess was only partly right: a true future purchase from the history appeared in an invalid response for only 1 of 11 users (6FA5BF), while discarded correct candidates affected 4 of 11. The cause is mainly the history-in-prompt design plus all-or-nothing validation, with a coverage effect for one user.
3. *A window gives longer prompts and more invalid outputs* — premise contradicted (shorter for 76 users); the length–invalid association holds within runs as a correlation.
4. *After repair the split-vs-mixed difference stays within one or two users* — the conclusion holds (p = 1.0000), but 3 users differ, in both directions.

**What worked.**
- Rebuilding the ground truth and recomputing every cell gave 0 mismatches, so the HW8 numbers are trustworthy as reported.
- Writing hypotheses before running each analysis exposed that my ablation premise was wrong.
- Saving raw responses let me test a different validator without new GPU time.

**What surprised me / did not work.**
- The prompt variable I studied matters less than the validator: repair changes nDCG more than any prompt change.
- The model often returns the CBF order unchanged or simply sorts the ISINs alphabetically.
- The 90-day window made most prompts shorter, not longer.

**Limitations.** 11 users with future purchases; one seed, greedy decoding, one small model; `json.dumps(sort_keys=True)` places the history after the candidates in split prompts (A08). The repair is post hoc. The remaining open question: the official evaluation set is not released yet, so my choice is validated only on development data.

**Next improvement.** Replace the all-or-nothing fallback by within-candidate repair (or one retry with the validation error), remove non-candidate history assets from the prompt, and re-run mixed vs split on a larger development window fixed before looking at results.

### Team Discussion

In HW8 our team agreed that each member evaluates their own variant of temporal history separation on a personal branch with the same starter, 100-user protocol and four baselines, and that comparability is ensured by a fixed PYTHONHASHSEED. Based on my HW3 results, I decided that my line of work for the final project uses within-candidate repair instead of the all-or-nothing fallback, removes non-candidate history assets from the prompt, and fixes the development window before comparing variants; I brought this to the team as the proposed common ranker.

### Personal Contribution

I proposed the controlled split design and the HW3 analysis plan (independent re-evaluation, ablation framing, failure analysis, repair sensitivity), wrote the hypotheses before the analysis, executed the Kaggle inference runs myself (commit `e65a8a1`), did the hand checks, and interpreted the results; the code was written by the AI agent under my direction. *Shared:* team repository, starter, baselines, research direction. *Own:* branch `ruslan-myagdeev/hw3-ablation-failure-analysis`, all runs and numbers here, this report. Teammates' results are not used.

## 6 AI Usage Disclosure

- **Tools.** Claude Code (Claude Opus 5.5) as the coding agent in this session: the three analysis scripts, running them, and the report draft. GPU inference was executed by me on Kaggle for this project at commit `e65a8a1`.
- **How AI was used:** code generation, data analysis, checking code paths (validation, fallback, cache), drafting text.
- **Verified personally:** the two hand nDCG values for 5087D2 and the Popularity means (§4.3); the raw response of 5087D2; I read every script output before accepting a conclusion and recorded my hypotheses before each analysis.
- **Trusted without verification:** the per-ISIN categorisation (candidate / history / not in dataset), the coverage and oracle computations, the token and length groupings of the ablation, and the repair code beyond user 5087D2 — I did not recompute these by hand.
- **Session log:** `myagdeev_a09_session.json`.

## References

[1] J. Sanz-Cruzado, N. Droukas, and R. McCreadie, "FAR-Trans: An Investment Dataset for Financial Asset Recommendation," arXiv:2407.08692, 2024 (accepted at the IJCAI-2024 Workshop on Recommender Systems in Finance). [Online]. Available: https://arxiv.org/abs/2407.08692. [Accessed: 2026-11-25].

[2] University of Glasgow, "FAR-Trans: An Investment Dataset for Financial Asset Recommendation," research data collection, 2024, doi: 10.5525/gla.researchdata.1658. [Online]. Available: https://researchdata.gla.ac.uk/1658/. [Accessed: 2026-11-25].

[3] Y. Hou et al., "Large Language Models are Zero-Shot Rankers for Recommender Systems," in Proc. European Conf. on Information Retrieval (ECIR), 2024. [Online]. Available: https://arxiv.org/abs/2305.08845. [Accessed: 2026-11-25].

[4] Qwen, "Qwen3-1.7B," Hugging Face model card. [Online]. Available: https://huggingface.co/Qwen/Qwen3-1.7B. [Accessed: 2026-11-25].

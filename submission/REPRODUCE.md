# Sigma Boys · FAR-Trans · GSB 433 v2

Gleb Alektorov, David Kambetov and Ruslan Myagdeev. [Registered repository](https://github.com/dkambetov-svg/llm4rec-far-trans). The source snapshot included here is sufficient for the selected method. The row identifiers in results/EVIDENCE.md are run IDs. Run all commands from the archive root on macOS or Linux. Use a fresh directory to prevent mixing runs.

## Verify the submitted file without a GPU

Install the course kit under `info/data/FAR_Trans_GSB_Final_433_v2/` so that it contains protocol.json and users.txt. Place the [Glasgow ZIP](https://researchdata.gla.ac.uk/1658/1/FAR-Trans.zip) in `data/FAR-Trans.zip` or extract its four CSVs under `data/FAR-Trans/`. The starter source is checked against the kit. Use CPython 3.13.7, LF and the standard library for verification.

```bash
export PYTHONHASHSEED=0
python3 -m shared setup
python3 -m submission.verify
```

The second command checks the exact CSV and runs the unmodified evaluator without a method filter. The expected method is B, 433 users and 4,330 predictions, nDCG@10 **0.5166859256008466**. For a direct check use

```bash
python3 info/data/FAR_Trans_GSB_Final_433_v2/fkn_final_evaluate.py --data-dir data/FAR-Trans --predictions predictions.csv
```

The only prediction file for submission is the root CSV. The evidence folder contains aggregate outputs. In the Git working tree use `python3 -m submission.verify outputs/generative/official_B_v1/predictions.csv`. The paper's Table 2 uses one run per row. See results/EVIDENCE.md for exact scores, fallback counts, timings, CSV hashes and run revisions. Prompts and generation used 915e82b9d4ac9b7f37888cbf4786373562933a6a. The replay manifests record b8eea4ba766688dff204d08170190e239bc8b999. Both revisions contain byte-identical prompts.py, generate.py, recovery.py and replay.py. The main PDF links to the latter. The 17 July runs were locked at 55b6674 and B at aa68c37147c307b1c57e3d79275cbafa7ef5ac31 before official evaluation. The archive includes a source checksum list for independent verification.

## Trace Table 2

The file evidence/official_B_v1.json is the evaluator record for the root CSV. The nine single-method runs have evaluator records under evidence. The supplied Ranker R is a separate comparison documented in results/generative/official_R.json. Original comparison CSVs stay private. Each run ID maps to outputs/ROLE/RUN/predictions.csv. A, B and D use the generative role. The other single-method runs use classical. C is official_P2. The exact nine prediction hashes and the historical code revisions are in results/EVIDENCE.md. The complete reference setup and prediction provenance are in evidence/provenance.json. The 17-run July roster and the frozen five-way selection can be checked against evidence/july_selection.json. The paired bootstrap is development-only. No individual GSB targets are included.

## Regenerate B and the A/D comparisons

Use the same private environment for inputs and generation. No customer data should be uploaded to a public service. Generation dependencies were torch 2.14.1+cu130 on a Tesla T4, transformers 4.57.6, Python 3.13.18. For prompts use transformers 4.57.6, tokenizers 0.22.2, Jinja2 3.1.6. Use a CUDA-compatible torch installation. Scripts request the public Qwen/Qwen3-1.7B revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e. No fine-tuning, private key or adapter is required for B.

```bash
export PYTHONHASHSEED=0
python3 -m shared prepare official
python3 -m shared.check official
python3 -m methods.generative.prompts official --tokenizer
mkdir -p outputs/generative/journals
python3 methods/generative/generate.py --prompts outputs/generative/prompts/official_gen_v1.jsonl --out outputs/generative/journals/official_journal_v1.jsonl
python3 -m methods.generative.replay official outputs/generative/journals/official_journal_v1.jsonl
python3 -m shared score --frozen outputs/generative/official_A_v1 outputs/generative/official_B_v1 outputs/generative/official_D_v1
```

The generator chooses FP16 for T4 and BF16 on newer devices. Use T4 for the closest match. One greedy answer per user, batch one, no thinking, input limit 7,680 and output cap 512 tokens. Generation took 2,581.624 s excluding model loading, preprocessing and replay. No common end-to-end tie-break timing is claimed. Journal hashes include actual timings. Fresh GPU results may also differ across kernels. Never overwrite the original submission after regenerating. Replaying a fixed journal is deterministic and requires only the standard library. Original journals and user histories are excluded for privacy.

The 34 invalid answers all retained at least one valid candidate. A used 34 full fallbacks. B and D used zero. Three policies share the same journal. The supplied parser with fallback reproduced A on all 1,033 team responses. This parser check is separate from the full supplied Ranker run below.

## Course Ranker R in Table 2

David Kambetov ran the unmodified course Ranker on all 433 GSB users with its own CBF-50 shortlist and prompt. [Original run record](https://github.com/dkambetov-svg/llm4rec-far-trans/blob/9f9641fccbe4fd978af2097f3321228e2591a28e/results/generative/official_R.md). The official evaluator returned 0.19786572328445057 for llmrank and 0.19189156453440592 for candidate_order_first10. This comparison uses its own original order. R and B differ in retrieval, prompt and precision. No selection decision used R.

R used Qwen3-1.7B on a Colab Tesla T4 with the same model revision, torch and transformers versions as above, and the course CUDA BF16 setting. The resumed session used 312 cached responses and 47 new ones. Another 74 prompts exceeded the 8,192-token budget with 512 reserved, leaving 359 responses. Of these, 61 were accepted, 242 failed the membership check and 56 failed the duplicate check. All 372 fallbacks returned the original first ten CBF items. End-to-end timing is unavailable.

From the archive root with a locally cached checkpoint, use a fresh directory for this optional comparison.

```bash
KIT=info/data/FAR_Trans_GSB_Final_433_v2
R=outputs/course_ranker
python3 "$KIT/far_trans_llm_baselines/ranker.py" --data-dir data/FAR-Trans --output-dir "$R" --users-file "$KIT/users.txt" --cutoff 2021-09-01 --horizon-days 60 --candidate-count 50 --model Qwen/Qwen3-1.7B --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e --device cuda --on-invalid fallback
python3 "$KIT/fkn_final_evaluate.py" --data-dir data/FAR-Trans --predictions "$R/predictions.csv" --method llmrank
python3 "$KIT/fkn_final_evaluate.py" --data-dir data/FAR-Trans --predictions "$R/predictions.csv" --method candidate_order_first10
```

Only this comparison uses a multi-method input. The original CSV remains with David. During integration we independently reproduced the CBF control and all 74 context overflows, using the official snapshot and `python3 -m submission.ranker --tokenizer PATH_TO_LOCAL_QWEN_TOKENIZER`. To verify both scores against the author's original file use `python3 -m submission.ranker --csv PATH_TO_ORIGINAL_R_CSV`. The latter checks its exact SHA before evaluating. The root predictions.csv contains B only.

## Comparisons

For development repeat the generation commands above substituting may or july for official. Generate the base controls separately for each split, adding P0 and P1 after P2 for development. Run the following in a fresh output directory with the official snapshot prepared. The train and predict steps need the CPU libraries listed below.

```bash
python3 -m shared baseline official popularity cbf latest_buy latest_buy_or_sell P2
python3 -m shared prepare train1 train2 train3 train4 train5
python3 -m methods.classical.train L_v1 train1 train2 train3 train4 train5
python3 -m methods.classical.predict L_v1 official official_L_v1
python3 -m shared score --frozen outputs/classical/official_popularity outputs/classical/official_cbf outputs/classical/official_latest_buy outputs/classical/official_latest_buy_or_sell outputs/classical/official_P2 outputs/classical/official_L_v1
```

The independently repeated L run used Python 3.12.8 with LightGBM 4.7.0 and NumPy 2.5.5 on CPU. macOS also needs OpenMP. To run the post-selection information control after preparing all training and development snapshots, use `python3 -m methods.classical.matched`. Run the paired analysis on development data with `python3 -m methods.generative.analyze july outputs/generative/journals/july_journal_v1.jsonl`. Its printed case includes an answer fragment, so keep that output private.

The development-only S0/S1/S5, M4 and fusion research used a separate GPU worker. Their scripts in methods/scoring_fusion require the original temporary worker setup for remote calls. They are unnecessary for generating B. Historical comparisons and adapter settings are in results/scoring_fusion. The independent all-runs audit `python3 -m paper.evidence` requires all original private run directories. Rebuilding the selected method or assessing the enclosed CSV has no such dependency.

The official protocol, starter and supplied parser come from the instructor's FAR-Trans kit. No evaluation targets enter the prediction scripts. The paper describes author roles, prior work and AI assistance.

## Changes after the single review

The final paper separates raw validity, fallback use and delivered validity. It includes a paired table from the original official results. The exploratory sorted-set comparison in results/REVIEW_CHECKS.md uses May and July only. Reproduce it with `PYTHONHASHSEED=0 python3 -m paper.review_checks` after replaying both journals. No additional method was selected or scored on GSB. The review link in the PDF grants access to the review and is intended only for the course submission.

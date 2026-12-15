#let ink = rgb("#102c3c")
#let teal = rgb("#006759")
#let tint = rgb("#e3f3ee")
#let repo = "https://github.com/dkambetov-svg/llm4rec-far-trans"
#set document(title: "Recovering invalid top-ten rankings in FAR-Trans", author: ("Gleb Alektorov","David Kambetov","Ruslan Myagdeev"))
#set page(paper: "a4", margin: (x: 18mm, top: 19mm, bottom: 18mm),
 header: context [#set text(size:8pt,fill:teal,weight:"bold")
 SIGMA BOYS  /  LLM4REC #h(1fr) FAR-TRANS    +    GSB 2026 #v(3pt)
 #line(length:100%,stroke:0.6pt+teal)],
 footer: context [#set text(size:8pt,fill:ink)
 HSE  /  Graduate School of Business #h(1fr) #counter(page).display("01")   /   04])
#set text(font:"Libertinus Serif",size:11.6pt,fill:ink,lang:"en")
#set par(leading:0.60em,spacing:0.77em)
#show link: it => text(fill:teal,underline(it))
#show heading: it => block(above:10pt,below:5pt,text(font:"Avenir Next",weight:"bold",size:if it.level==1 {18pt} else {13pt},fill:if it.level==1 {ink} else {teal},it.body))
#let note(body) = block(width:100%,inset:9pt,fill:tint,stroke:(left:2pt+teal),body)
#let small(body) = text(size:9.9pt,body)
#let tab(cols,highlight, ..cells) = {
 set text(size:10.3pt)
 set par(leading:0.35em)
 table(columns:cols,align:(x,y)=>if x==0 {left} else {right},stroke:none,
  fill:(x,y)=>if y==0 {ink} else if highlight.contains(y) {tint} else if calc.even(y) {rgb("#f3f5f6")},
  inset:(x:6pt,y:4pt),
  ..cells.pos().enumerate().map(((i,c))=>if i < cols.len() {text(fill:white,weight:"bold",c)} else {c}))
}
#text(font:"Avenir Next",size:24pt,weight:"bold")[Does partial recovery improve invalid recommendation lists?]
#v(2pt)
#text(size:13pt,fill:teal)[Recovering Qwen top-ten rankings in FAR-Trans]
#v(3pt)
*Gleb Alektorov  ·  David Kambetov  ·  Ruslan Myagdeev*
#v(3pt)
#note[*Abstract.* A language model can repeat an asset identifier even when the rest of its recommendations are usable. We replay one Qwen3-1.7B answer per investor under three policies. On the 433 official GSB users, partial recovery eliminated 34 full fallbacks but reduced mean nDCG\@10 from 0.516948 to 0.516686. Putting retained items in candidate order scored 0.517300. Keeping the model's order erased the small gain from recovery in candidate order. The original candidate order scored 0.519278 and a learned classical ranker reached 0.534989. These results separate output validity from purchase-ranking quality.]
== 1   Research question and prior work
When Qwen produces an invalid list, how does retaining valid unique assets in model order and filling the gaps change mean nDCG\@10 relative to full fallback on the GSB cohort? We replay identical raw answers and require a parsed array for recovery.

RankGPT removes duplicate and invalid passage indices and appends missing indices in input order [1]. That document-ranking procedure leaves open whether partial recovery can beat a strong purchase-based fallback. We test this in a ten-of-fifty task with financial identifiers and isolate the effect of ordering the retained subset. Hou et al. [2] report sensitivity to candidate order and recency cues. We fix both, including the timestamp convention. Agreement with the initial ranking alone cannot identify position bias.
== 2   Protocol and information boundary
FAR-Trans [3] records retail investment transactions. For a cutoff $t$, each target is a distinct eligible asset bought in the 60 days starting at $t$. Repeats count. The course pipeline drops exact duplicates and reconstructed positions with negative transaction IDs (38,019 rows). We use only prior events, as-of metadata and assets with a positive close before $t$. Calendar dates do not reveal within-day order.

We sum $1 / log_2 (r+1)$ for hits at ranks $r=1,...,10$ and divide by the ideal sum for up to ten targets, including those outside retrieval. Empty targets score zero. The primary metric averages over everyone. Each development cohort takes 300 warm users in fixed hash order with a buy during the prior three months, excluding the official roster and a 100-user teaching sample defined on 1 June. These later rosters can affect who enters May, but never enter ranking features. May and July share 142 users, so these checks are dependent.
#tab((1fr,auto,auto,auto,auto),(3,),
 [Window starts in 2021],[Users],[Buyers],[Assets],[Purpose],
 [1 May],[300],[89],[764],[Development],
 [1 July],[300],[85],[774],[Selection],
 [1 September],[433],[433],[785],[Official GSB])
The official list requires a June–August purchase and at least three distinct eligible purchases during 1 September–30 October. This future-conditioned cohort changes the denominator and purchase mix. Scores across windows are not directly comparable. We never use cohort membership as a feature.
== What can recovery change?
Valid lists contribute zero. The overall difference equals the invalid fraction times the mean difference on invalid responses. Even an invalid response can leave the list unchanged. We measure list changes on every split and individual score changes on development only.
#pagebreak()
= 3   From purchase histories to ranked lists
== Retrieval and the classical controls
*P0* takes the first 50 content-based candidates. The course CBF compares normalized attribute vectors with a purchase-weighted profile. *P1* first inserts up to ten distinct purchases by recency. *P2* instead starts with up to 20 assets by descending sum of $2^(-"age"/30)$ over their purchases, with age in days. Both fill from CBF, skipping duplicates. Ties in the prefix use ascending ISIN. We selected P2 by May top-ten performance. *C* is its first ten, the matched retrieval control.

*L* is LightGBM LambdaRank [4], trained on five 60-day windows starting 1 July, 1 September and 1 November 2020, then 1 January and 2 March 2021. We kept 6,390 groups with a positive and a negative among 50 candidates. A single model uses 100 trees, 15 leaves, learning rate 0.05 and seed 42. Its 22 features include recency, frequency, repeat intervals, sales, content similarity and market-wide buyer counts. No groups are filtered from evaluation.
== One answer, three policies
The prompt gives the customer type, risk level and investment capacity with missingness and estimation status, all-time buy counts, the last 15 buys in chronological order with repeats, the latest event, and 50 ordered candidates with ISIN, name and category information. Same-day ties use ISIN. No customer ID enters the prompt. We request ten distinct candidate ISINs as a JSON array. We use Qwen3-1.7B, greedy decoding, thinking off, one request per user, batch one and no retries. All prompts fit the 7,680-token input budget. We reserve 512 tokens for output.

After a JSON failure we try a code fence or the outer array substring once. We accept exactly ten distinct in-pool strings. All policies agree on valid lists. For an invalid array let $K$ be the first ten distinct in-pool strings in response order, or the empty list when parsing fails.
#note[*A  /  Full fallback*  Return C. The supplied Ranker parser with fallback reproduces A on all 1,033 answers. This tests the course fallback on our P2 pool and prompts. Running the optional example end to end would also change retrieval and prompt wording.\
*B  /  Recovery*  Start with $K$. Append unselected P2 candidates in order until there are ten.\
*D  /  Order ablation*  Sort $K$ by P2 position first, then use the identical fill as B.]
B and D always contain the same ten assets. Their contrast isolates ordering within the retained block. D versus A includes both selection and the priority given to that block. It cannot isolate membership alone.
#small[*Worked example.* Let the pool be 1 through 50 and let Qwen return 7, 7, X, 3. A starts 1, 2, 3. B starts 7, 3, 1. D starts 3, 7, 1. With 7 as the only target the respective scores are 0.333, 1.000 and 0.631. This synthetic check is covered by the recovery tests.]
== Alternative rankers and fusion
Following the first-token idea of FIRST [5], S0 uses frozen Qwen3-1.7B to rank 50 single-token labels by next-token logits. S1 and S5 adapt Qwen3-1.7B on 1,024 and 6,390 groups using one epoch of pairwise logistic loss, rank-8 LoRA on query/value projections, scale parameter 16 and dropout 0.05. S5 trains 1,605,632 parameters in 899 s on an RTX 3080 Ti. M4 uses frozen Qwen3-4B-Instruct-2507 in BF16. These rankers use candidate attributes, initial ranks, buy counts and recency with local labels.

F combines P2 with B and H combines L with M4. For one-based ranks, the score is $0.75/(10+r_"base") + 0.25/(10+r_"signal")$. Unlisted items receive zero signal contribution. Ties keep base order. May screening also covered quantization, larger models through 8B, reranking and embeddings. For example, the 8B NF4 hybrid scored 0.172371 against L's 0.173487. Across all 300 May users, shuffling S1 candidate rows while retaining explicit ranks reduced mean nDCG from 0.167263 to 0.141890 (seed 43). This exploratory sensitivity check concerns S1 only. May estimates reflect model screening.
#pagebreak()
= 4   Development and selection
#small[*Table 1.* Mean nDCG\@10 over all 300 users in each development window. The final column conditions on the 85 July buyers. Shaded rows were eligible LLM submissions. P0 and CBF have identical top tens. Rounding is for display only.]
#tab((1fr,auto,auto,auto),(9,10,11,12,13),
[Method],[May · all],[July · all],[July · buyers],
[Popularity],[0.095751],[0.097366],[0.343645],
[CBF / P0],[0.115640],[0.103148],[0.364050],
[Latest buy],[0.171362],[0.165269],[0.583301],
[Latest buy or sell],[0.172084],[0.164299],[0.579880],
[P1],[0.168299],[0.162522],[0.573607],
[C / P2],[0.171921],[0.164981],[0.582288],
[L · LambdaRank],[0.173487],[0.168403],[0.594362],
[D · retained block in P2 order],[0.171980],[0.166431],[0.587403],
[A · fallback],[0.171729],[0.166031],[0.585991],
[*B · recovery*],[0.171980],[*0.166431*],[0.587403],
[F · P2 + B],[0.172197],[0.166410],[0.587330],
[S5 · 6,390 groups],[0.169929],[0.163522],[0.577136],
[H · L + M4],[0.176251],[0.165765],[0.585053],
[S0 · frozen],[0.139441],[0.134815],[0.475818],
[S1 · 1,024 groups],[0.167263],[0.166522],[0.587726],
[M4 · frozen],[0.132993],[0.138361],[0.488334],
[Matched LambdaRank · post hoc],[0.171689],[0.164274],[0.579791])
*Selection.* May favored S5 among direct scorers and H among hybrids. H gained 0.002764 over L in May (paired 95% interval −0.001203 to 0.007531) and lost 0.002637 in July. We locked 17 July runs before scoring. Within our Ranker track we chose the highest unrounded all-user mean among five LLM variants that changed at least one control list. B led by 0.0000207 over F. S1 scored higher but was a diagnostic, as was D. Only May's chosen direct scorer S5 advanced. L won the classical comparison. We fixed B before opening GSB. July is selection data, so its tiny margin carries no claim of generalization.

*Information control.* L sees sales and other buyers. To check a classical model with the same available inputs as the prompt, we also trained LambdaRank on P2 position, buy counts, recent dates, profile values and status, and token overlap from names and attributes. It uses the same historical supervision as L. This post-selection development check cannot attribute the small gap to model architecture.
== How many users drive the effect?
May had 27 invalid answers, 24 recoverable. B improved four scores and hurt none. July had 33 invalid answers, 32 recoverable. Two scores rose and one fell. B and D tied per user on both splits. With 10,000 paired user resamples (seed 42), descriptive 95% intervals for B−A were [0.000014, 0.000563] and [−0.000027, 0.001205]. Dropping the largest absolute change from each sample left +0.000149 and +0.000023. These intervals omit model selection, training and time variation.
#note[*A traceable failure.* The largest July drop had five targets. P2 contained three, at ranks 2, 5 and 9. Qwen returned positions 1–8, 3, 10. A restored the first ten. B kept position 10 and filled position 9 last. The hit moved from ninth to tenth, lowering nDCG from 0.447289 to 0.443231. Both lists contained exactly the same assets. The other two targets were unreachable.]

*Counterexample.* In May, we selected the first invalid response with a reachable target and imperfect nDCG. Its only target was at rank six. Retaining seven unique items and filling three moved it to fifth. The score rose from 0.356207 to 0.386853. Both examples follow the case selection rule in the analysis code.
#pagebreak()
= 5   Official results and implications
#small[*Table 2.* GSB v2, 433 users, 1 September 2021 cutoff. Each row uses a separate one-method file and the course evaluator. The main comparison is A versus B. All users have purchases.]
#tab((1fr,auto,auto,auto),(7,8),
[Method],[Source],[nDCG\@10],[Full fallback],
[Popularity],[Catalogue],[0.216381],[—],
[CBF],[Catalogue],[0.191892],[—],
[Latest buy],[Catalogue],[0.501732],[—],
[Latest buy or sell],[Catalogue],[0.487530],[—],
[C · original order],[P2],[0.519278],[—],
[L · LambdaRank],[P2],[0.534989],[—],
[A · discard invalid lists],[P2],[0.516948],[34 / 433],
[*B · selected method*],[P2],[*0.516686*],[0 / 433],
[D · reorder retained items],[P2],[0.517300],[0 / 433])
*Answer.* Recovery reduced nDCG by 0.000262. All 34 invalid answers retained at least one asset. B changed 33 top tens relative to A and changed membership in only 16. Of the 34 errors, 21 involved only duplicates, 10 only out-of-pool entries and three both. All 433 responses parsed as ten-element arrays. The 399 valid answers contribute zero to B−A. Thus the mean change among invalid responses is $433/34$ times the overall change, or −0.00333. This follows from aggregate scores without reading individual official targets.
#note[*Where the loss arises*   B−A = (D−A) + (B−D). The two terms are +0.00035256 and −0.00061424 respectively. Only 14 lists differ between B and D. The model's ordering reversed the gain from retaining items in candidate order.]
B exceeded Latest Buy by 0.014953 but trailed C by 0.002592 and L by 0.018303. Thus the comparison with Latest Buy cannot establish a benefit from the LLM. Retrieval matters. In May P2 covered 117/117 repeat targets and 14/84 new ones. In July it covered 112/112 and 8/43. Perfect in-pool ordering could reach only 0.2244 and 0.2365 respectively. The model may know later company facts. Repeated users and the buyer-conditioned official cohort limit generalization. These scores measure purchases, without establishing profit or suitability.

*Interpretation.* Of 399 valid responses, 224 exactly reproduced C. On the 34 invalid responses, B retained nine distinct candidates 19 times. The count of full fallbacks avoided therefore overstates changes in membership. The official evaluator reports aggregates only. We limit bootstrap intervals to development and make no population-level significance claim. For a future deployment test, compare both repairs against C on another time window before adopting either.
== 6   Credit and reproducibility
#small[*Ruslan Myagdeev* developed the classical controls and audited a six-target May case by hand. *David Kambetov* checked sample prompts, ran Qwen and verified the journals. *Gleb Alektorov* led scoring, adaptation, fusion and integration. Claude Code and Codex assisted coding, testing, analysis and drafting. Hash comparisons, replay and metric checks were automated.

#link(repo)[Team repository] · Generator and parser #link(repo+"/tree/b8eea4ba766688dff204d08170190e239bc8b999")[b8eea4b] · July lock 55b6674 · selection aa68c37. Run #raw("python3 -m submission.verify") from the code package with the GSB kit and data installed. The original CSV hash begins #raw("37fb4414261c0d6e"). Qwen revision #raw("70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"), Transformers 4.57.6, T4 FP16. Official generation took 2,581.6 s excluding setup and replay. All 1,033 prompt hashes matched. See README for regeneration and results/EVIDENCE.md for run IDs and full CSV hashes. The selected run is #raw("official_B_v1"). Its evaluator output is #raw("evidence/official_B_v1.json").]
#let review = sys.inputs.at("review",default:"")
#if review != "" [#link(review)[*Official AI review for Sigma Boys*]]
#v(3pt)
#small[*References*  #link("https://arxiv.org/abs/2304.09542")[[1] Sun et al. RankGPT, 2023] · #link("https://github.com/sunnweiwei/RankGPT/blob/main/rank_gpt.py#L191-L205")[Code] · #link("https://arxiv.org/abs/2305.08845")[[2] Hou et al. LLMRank, 2024] \
#link("https://arxiv.org/abs/2407.08692")[[3] Sanz-Cruzado et al. FAR-Trans, 2024] · #link("https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html")[[4] Ke et al. LightGBM, 2017] \
#link("https://arxiv.org/abs/2406.15657")[[5] Gangi Reddy et al. FIRST, 2024] · GSB Final Evaluation Instructions v2, course kit.]

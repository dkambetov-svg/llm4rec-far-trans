#let navy = rgb("#102c3c")
#let green = rgb("#006759")
#let amber = rgb("#a44724")
#let mint = rgb("#e3f3ee")
#set page(width: 320mm,height:180mm,margin:(x:19mm,y:18mm),
 header: context [#set text(size:11pt,fill:green,weight:"bold")
 SIGMA BOYS   /   LLM4REC #h(1fr) GSB    ·    FAR-TRANS #h(14pt) #counter(page).display("01")],
 footer:[#line(length:100%,stroke:.6pt+green)])
#set text(font:"Avenir Next",size:21pt,fill:navy)
#set par(leading:.55em,spacing:.8em)
#let title(body) = block(below:17pt,text(size:32pt,weight:"bold",body))
#let banner(body) = block(fill:mint,width:100%,inset:14pt,text(size:19pt,body))
#let stat(a,b) = [#text(weight:"bold",size:40pt,fill:green,a) #linebreak() #text(size:17pt,b)]
#let item(a,b) = grid(columns:(18%,1fr),gutter:12pt,text(fill:green,weight:"bold",a),b)
#v(20pt)
#text(size:39pt,weight:"bold")[Does partial recovery improve invalid recommendation lists?]
#v(13pt)
Recovering invalid top-ten rankings from Qwen3-1.7B
#v(14pt)
#grid(columns:(1fr,1fr,1fr),gutter:12pt,
stat("433","official GSB users"),stat("34 → 0","full fallbacks"),stat("−0.000262","change in mean nDCG@10"))
#v(17pt)
#text(size:16pt,fill:green)[Gleb Alektorov   /   David Kambetov   /   Ruslan Myagdeev]
#pagebreak()
#title[One answer per user, three ways to read it]
We hold the 50 candidates, their order, the prompt and the raw answer fixed. Only invalid responses can change the contrast.
#item("A",[Discard the invalid response. Return the original first ten.])
#item("B",[Keep valid unique identifiers in model order. Fill from the original list, skipping duplicates.])
#item("D",[Keep exactly the same items as B. Reorder the retained block by candidate position before filling.])
#banner[*B − A* measures total recovery.   *B − D* isolates retained order. \
The recovery idea comes from RankGPT. We test it for ten-of-fifty asset recommendation.]
#pagebreak()
#title[We selected the method before viewing GSB]
#item("History",[Buy counts and recent events strictly before each cutoff. Retrieve up to 20 past assets by decayed frequency, then fill to 50 by content similarity.])
#item("May",[89 buyers / 300 users. Choose the pool, screen direct scores and rank fusion. The strongest May hybrid combined LambdaRank and Qwen3-4B.])
#item("July",[85 buyers / 300 users, 142 users shared with May. We locked 17 runs. B led five eligible LLM methods at 0.166431, just above fusion F at 0.166410. LambdaRank reached 0.168403.])
#banner[*September–October 2021*   All 433 official users bought at least three eligible assets. This selection prevents direct score comparisons with July.]
#pagebreak()
#title[Recovery eliminated fallback but lowered quality]
#grid(columns:(1fr,1fr),gutter:23pt,
 [#set text(size:18pt)
 #table(columns:(1fr,auto),align:(left,right),stroke:none,inset:6pt,
 fill:(x,y)=>if y in (3,4) {mint},
 [*GSB · 433 users*],[*nDCG\@10*],
 [Latest Buy],[0.501732],
 [Original order C],[0.519278],
 [A · fallback],[0.516948],
 [*B · recovery*],[*0.516686*],
 [D · retained block sorted],[0.517300],
 [LambdaRank L],[0.534989])],
 [#text(size:30pt,fill:green,weight:"bold")[399 / 433] \
 Valid raw responses. All three policies delivered 433 valid lists.

 *33* lists changed between A and B. Only *16* changed membership.

 *14* lists differed between B and D. All contained the same assets.])
#banner[D − A gained 0.000353. Preserving model order cost 0.000614. The net effect was negative. The initial candidate order beat all three policies.]
#pagebreak()
#title[How does the supplied Ranker compare?]
#text(size:17pt)[GSB · same 433 users · mean nDCG\@10 · higher is better]
#table(columns:(1fr,auto,auto,auto),align:(left,right,right,right),stroke:none,inset:9pt,
 fill:(x,y)=>if y==0 {mint},
 [*Pool and method*],[*Original*],[*Reranked*],[*Change*],
 [CBF-50 · course Ranker R],[0.191892],[0.197866],[#text(fill:green)[+0.005974]],
 [P2 · our recovery B],[0.519278],[0.516686],[#text(fill:amber)[−0.002592]])
*R used 61 model rankings and 372 full fallbacks.* The prompt exceeded the context limit for 74 users. Another 242 answers contained out-of-pool IDs and 56 failed the duplicate check.
#banner[Compare each ranker with its own initial order. R and B use different shortlists, prompts and precision. Only B versus A isolates recovery.]
#pagebreak()
#title[One duplicate pushes a hit down a rank]
July case with the largest B−A loss. Numbers stand for initial candidate positions. The three reachable purchases are green.
#v(8pt)
#let ranks(label,items,note) = grid(columns:(4fr, ..(1fr,)*10, 4fr),gutter:4pt,align:horizon,
 text(weight:"bold",fill:green,label),
 ..items.enumerate().map(((i,x))=>block(width:100%,inset:(y:8pt),fill:if x==3 and i==8 {amber} else if (2,5,9).contains(x) {green} else {rgb("#edf1f4")})[
 #align(center,text(size:18pt,weight:"bold",fill:if (2,5,9).contains(x) or (x==3 and i==8) {white} else {navy},str(x)))]),
 align(right,text(size:18pt,note)))
#ranks("Qwen",(1,2,3,4,5,6,7,8,3,10),"duplicate")
#ranks("A",(1,2,3,4,5,6,7,8,9,10),"0.447289")
#ranks("B and D",(1,2,3,4,5,6,7,8,10,9),"0.443231")
#v(5pt)
#banner[The fill restores asset 9 at rank ten. Both lists contain the same ten assets. Two more purchases were outside the pool and could never be recovered.]
#pagebreak()
#title[How to verify the result]
#item("C1",[Compare A and B in Table 2. A reproduces the course fallback on our answers. R uses its own CBF inputs. D checks order. C tests whether reranking beat retrieval.])
#item("C2",[Run #raw("python3 -m submission.verify") with the course kit. It checks the original B file, all 4,330 predictions and the official evaluator.])
#item("Record",[July lock 55b6674   ·   B selection aa68c37 \
CSV SHA-256 starts 37fb4414261c0d6e \
Official unrounded score 0.5166859256008466])
#banner[*Takeaway*   Validity and ranking quality can move in opposite directions. A purchase hit says nothing about financial return or suitability.]

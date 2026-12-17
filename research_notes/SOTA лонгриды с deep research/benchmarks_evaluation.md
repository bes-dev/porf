# Benchmarks, evaluation methods and leaderboards for deep research agents and long-form generation (state as of 29 Nov 2026)

Reading notes for the writer:
- Every leaderboard number carries its snapshot date and judge. Numbers from different judges, benchmark versions or harnesses are NOT comparable; this is the single most common source of confusion in this area.
- "Aggregator" = third-party site that republishes scores (benchlm.ai, llm-stats.com, cellcog.ai etc.); treated as lower-confidence than papers, repos and official leaderboards.
- Several official leaderboards (HF Spaces for DeepResearch Bench, BrowseComp-Plus, EQ-Bench tables) render client-side and could not be read directly; this is flagged in Gaps.

## 1. What are the main benchmarks and what exactly do they measure?

### Takeaway
The field has split into two families: (a) report-quality benchmarks that grade a long cited report with LLM judges (DeepResearch Bench I/II, LiveResearchBench/DeepEval, ResearchRubrics, MiroEval, DeepScholar-Bench, ReportBench, DRBench) and (b) short-answer browsing benchmarks that grade a single verifiable answer (BrowseComp family, GAIA, HLE-with-search, FutureSearch DRB, Mind2Web 2 in between). The 2026 trend is away from holistic 0-10 scores toward large sets of expert-written binary rubrics, claim-level factuality checks, and process (trajectory) evaluation.

### Cited Findings

**DeepResearch Bench (DRB I; USTC / muset-ai; ICLR 2026)**
- 100 PhD-level tasks (50 English, 50 Chinese) across 22 domains; topic distribution derived from 44,019 filtered deep-research queries out of 96,147 raw user queries — [DRB paper](https://arxiv.org/html/2506.11763)
- RACE (report quality): judge LLM generates task-specific weights and criteria for four dimensions (Comprehensiveness, Insight/Depth, Instruction-Following, Readability), scores the target report and a high-quality reference report against the same criteria; final score = S(target) / (S(target) + S(reference)), so ~50 means parity with the reference — [DRB paper](https://arxiv.org/html/2506.11763)
- FACT (citations): judge extracts statement–URL pairs, dedups, fetches the page via Jina Reader, labels "support"/"not support". Citation Accuracy = supported / total pairs; Effective Citations = average number of supported pairs per task — [DRB paper](https://arxiv.org/html/2506.11763)
- Author-stated limitations: only 100 tasks; possible domain bias; human validation used three experts per task on 50 tasks × 4 agents; RACE scores are relative, so rankings matter more than absolute values — [DRB paper](https://arxiv.org/html/2506.11763)
- Judge changed in 2026: on 11 May 2026 the official RACE evaluator switched from Gemini-2.5-Pro to GPT-5.5 (Gemini-2.5-Pro deprecation), FACT judge to GPT-5.4-mini; dual-acceptance until 31 May 2026, only the GPT-5.5 leaderboard maintained after 1 June 2026; on 22 Sep 2026 the article-cleaning model was changed to GPT-5.6 Luna to cut cost. Pipeline v2 added chunk-based cleaning for very long articles — [DRB README](https://github.com/Ayanami0730/deep_research_bench)

**DeepResearch Bench II (same lab; arXiv v1 13 Jan 2026, released 6 Feb 2026, v3 10 Sep 2026)**
- 132 tasks across 22 domains, 9,430 binary rubrics (~71 per task: ~52.9 Information Recall, ~12.8 Analysis, ~5.7 Presentation), derived from open-access expert-written reports through a 4-stage LLM + human pipeline with 400+ expert hours — [DRB II paper](https://arxiv.org/html/2601.08536)
- Scoring: judge (Gemini-2.5-Pro in the paper) marks each rubric pass/fail in batches of 50; judge vs human on 10 labelled reports: accuracy 91.75, F1 89.57 (Gemini-2.5-Flash: 89.45 / 79.79; GPT-5: 88.36 / 78.28) — [DRB II paper](https://arxiv.org/html/2601.08536)
- Benchmark, scripts and all rubrics are public — [DRB II repo](https://github.com/imlrz/DeepResearch-Bench-II)

**LiveResearchBench + DeepEval (Salesforce AI Research; ICLR 2026)**
- 100 expert-curated, time-varying, user-centric queries (1,500+ human hours), 7 domains, 10 task categories — [LiveResearchBench paper](https://arxiv.org/html/2510.14240v4)
- DeepEval uses a different protocol per dimension: Presentation & Organization (10-item binary checklist; 98.3% human agreement), Factual & Logical Consistency (pointwise, score drops per detected inconsistency; 82%), Coverage & Comprehensiveness (per-query checklist), Analysis Depth (pairwise vs a fixed baseline, position-swapped; 92.5%), Citation Association (score drops per uncited claim; 85.9%), Citation Accuracy (agentic judge with web access counting invalid URLs, irrelevant URLs, unsupported claims). Judges: Gemini 2.5 Pro + GPT-5 ensemble — [LiveResearchBench paper](https://arxiv.org/html/2510.14240v4)
- The authors rejected single 0–10 holistic ratings because they reached under 60% agreement with humans — [LiveResearchBench paper](https://arxiv.org/html/2510.14240v4)
- Code at SalesforceAIResearch/LiveResearchBench; dataset release stated as "subject to institutional approval" — [LiveResearchBench paper](https://arxiv.org/html/2510.14240v4)

**ResearchRubrics (Scale AI; ICLR 2026)**
- 101 prompts in 9 domains, 2,593 expert-written criteria (20–43 per prompt), 2,800+ human hours; six axes: Explicit Requirements, Implicit Requirements, Synthesis of Information, Use of References, Communication Quality, Instruction Following; criteria weighted −5..5, mandatory/optional — [ResearchRubrics paper](https://arxiv.org/html/2511.07685v1)
- Ternary grading (1 / 0.5 / 0); judge–human Macro F1 is 0.72–0.76 with binary grading vs ~0.53–0.57 with ternary (Gemini-2.5-Pro best at 0.76) — [ResearchRubrics paper](https://arxiv.org/html/2511.07685v1)
- Prompts, rubrics and eval code released — [Scale ResearchRubrics](https://scale.com/research/researchrubrics)

**MiroEval (MiroMind; arXiv March 2026)**
- 100 tasks (70 text-only, 30 multimodal), refreshable; three layers: Synthesis quality (dynamic rubrics; Coverage, Insight, Instruction-following, Clarity, Specificity), Factuality (atomic claims labelled RIGHT/WRONG/CONFLICT/UNKNOWN by an agent with web access), Process (Search Breadth, Analytical Depth, Progressive Refinement, Critical Thinking, Efficiency, plus process↔report alignment) — [MiroEval paper](https://arxiv.org/html/2603.28407v1)
- Human ranking study: Kendall τ = 0.91 with 5 experts (10 systems, 5 queries); swapping GPT judge for Gemini preserved ranking; repeated runs std 0.3–0.6. Code at github.com/MiroMindAI/MiroEval. Caveat: authored by a vendor whose own system tops it — [MiroEval paper](https://arxiv.org/html/2603.28407v1)

**BrowseComp / BrowseComp-Plus**
- BrowseComp-Plus replaces live web search with a fixed curated corpus with human-verified supporting documents and mined hard negatives, to separate the LLM's contribution from the retriever's; measures accuracy, retrieval effectiveness, citation accuracy, search calls — [BrowseComp-Plus paper](https://arxiv.org/abs/2508.06600); published at ACL 2026 — [ACL Anthology](https://aclanthology.org/2026.acl-long.1023/)

**FutureSearch Deep Research Bench (different benchmark, confusingly similar name)**
- 169 real-world web-research tasks, each with 10k–100k frozen offline pages served through "RetroSearch" (emulates Google/Serper results against an archive); answer-accuracy-style scoring averaged per task category; reports cost and runtime per agent — [FutureSearch DRB](https://drb.futuresearch.ai/)

**Mind2Web 2**
- 130 long-horizon tasks requiring real-time browsing and synthesis, 1,000+ human hours; Agent-as-a-Judge with task-specific tree-structured rubrics checking correctness and source attribution; 10 systems plus humans evaluated — [Mind2Web 2 paper](https://arxiv.org/abs/2506.21506)

**DeepScholar-Bench (Stanford/Berkeley)**
- Live benchmark: write a cited related-work section for recent arXiv papers; scored on knowledge synthesis, retrieval quality, verifiability; no system exceeded a 31% geometric mean across metrics; code and data public — [DeepScholar-Bench paper](https://arxiv.org/abs/2508.20033)

**ReportBench (ByteDance)**
- Prompts reverse-engineered from published arXiv surveys, which act as gold references; agentic pipeline extracts citations and statements, verifies cited claims against sources and uncited claims against the web — [ReportBench paper](https://arxiv.org/abs/2508.15804)

**DRBench (ServiceNow; enterprise)**
- Per the current arXiv abstract (v2, 10 Mar 2026): 100 tasks across 10 domains, persona-grounded, requiring facts from both private enterprise sources (files, email, chat) and the open web; metrics: insight recall, factual accuracy, report quality; code/data at github.com/ServiceNow/drbench — [DRBench paper](https://arxiv.org/abs/2510.00172). A search summary of v1 described 15 tasks in 3 industries, so the benchmark was apparently expanded between versions — [DRBench v1 PDF](https://arxiv.org/pdf/2510.00172v1)

**DeepResearchGym (CMU)**
- Open sandbox: reproducible search API over ClueWeb22 and FineWeb (dense retrieval, DiskANN) plus LLM-judge evaluation extending the Researchy Questions benchmark (alignment with information need, retrieval faithfulness, report quality); free for research use; systems on it perform comparably to those on commercial search APIs — [DeepResearchGym paper](https://arxiv.org/abs/2505.19253)

**Deep Research Comparator (CMU; arena-style)**
- Open-source side-by-side platform: two anonymous agents per query, users vote on reports (Bradley-Terry ranking) and up/down-vote individual intermediate steps and text spans; pilot: 17 annotators, 176 queries, 1,281 step annotations, 593 span annotations; overall human preference matched static-benchmark rankings while fine-grained metrics diverged — [Deep Research Comparator paper](https://arxiv.org/html/2507.05495v2)

**Other 2025–2026 additions surfaced**
- DEER: 50 report tasks, 13 domains, taxonomy of 7 dimensions / 25 subdimensions — [DEER paper](https://arxiv.org/html/2512.17776v4)
- Dr. Bench: 214 expert-curated tasks, 10 domains, with reference bundles — [Dr. Bench paper](https://arxiv.org/html/2510.02190v2)
- Also seen but not read: DeepWeb-Bench (massive cross-source evidence) — [arXiv 2605.21482](https://arxiv.org/pdf/2605.21482); DR³-Eval (reproducible DR evaluation) — [arXiv 2604.14683](https://arxiv.org/pdf/2604.14683); FINDER/DEFT failure taxonomy ("How Far Are We from Genuinely Useful Deep Research Agents?") — [arXiv 2512.01948](https://arxiv.org/pdf/2512.01948)
- LongJudgeBench (June 2026) is a meta-benchmark of the judges themselves — see section 3 — [LongJudgeBench paper](https://arxiv.org/html/2606.01629v1)

### Inferences
- For a "research + narrative longread" pipeline, the report-quality family is the relevant one; browsing benchmarks test only the retrieval/reasoning half and say nothing about the written article.
- None of the named report benchmarks scores narrative craft. "Readability" (RACE), "Presentation" (DRB II, DeepEval), "Communication Quality" (ResearchRubrics) and "Clarity" (MiroEval) all measure structure/clarity of an analytical report, and all are near-saturated dimensions (see section 2), i.e. they cannot discriminate between a dry report and an engaging longread.
- Reference-relative scoring (RACE) is cheap but its absolute values move when the judge changes; rubric-based benchmarks (DRB II, ResearchRubrics) are more stable in meaning but each rubric set is tied to its tasks.

### Gaps
- BrowseComp-ZH, GAIA and HLE task definitions were not re-verified from primary sources in this pass (only leaderboard snippets were found).
- ReportBench task count and per-agent numbers, DeepResearchGym query-set size and metric definitions, and Mind2Web 2 exact scores are in the full papers, which were not read (abstracts only).
- FINDER/DEFT and LongCat-DeepResearch PDFs could not be parsed, so their contents are not included.
- No single authoritative 2026 survey of deep-research evaluation was found; the nearest is the Aug 2025 survey [Deep Research: A Survey of Autonomous Research Agents](https://arxiv.org/abs/2508.12752).

## 2. Current leaderboard standings: who leads, with numbers and dates; open source vs commercial

### Takeaway
On DeepResearch Bench (RACE) the top of the board in autumn 2026 is occupied by small specialised vendors and research scaffolds at ~55–57, well above the original Gemini/OpenAI Deep Research products (~48–50), but the entire field is compressed into a ~15-point band and most top entries are self-submitted. On rubric benchmarks the best systems still satisfy under 50% (DRB II) or under 70% (ResearchRubrics) of expert criteria. Open-source scaffolds on a frontier backbone (LangChain Open Deep Research + GPT-5, Deerflow+) match or beat commercial products on report quality but trail on citation accuracy in some evaluations; on browsing benchmarks frontier models now report 85–92% on BrowseComp.

### Cited Findings

**DeepResearch Bench I — RACE overall (higher is better; 50 = parity with reference report)**
- Original paper (mid-2025, Gemini-2.5-Pro judge) [OLD]: Gemini-2.5-Pro Deep Research 48.88 (Comp 48.53 / Insight 48.50 / Instr 49.18 / Read 49.44; citation accuracy 81.44%, 111.21 effective citations); OpenAI Deep Research 46.98 (C.Acc 77.96%, 40.79 eff.); Perplexity Deep Research 42.25 (C.Acc 90.24%, 31.26 eff.); Grok Deeper Search 40.24 (83.59%, 8.15 eff.); best non-DR "LLM with search" Claude-3.7-Sonnet 40.67 (93.68%, 32.48 eff.) — [DRB paper](https://arxiv.org/html/2506.11763)
- April 2026 (legacy Gemini judge): Grep Deep Research 56.27 at #1, ahead of CellCog Max 56.13 — [Parcha benchmarks repo](https://github.com/Parcha-ai/benchmarks); a search snippet of the DRB changelog reported Xiaoyi DeepResearch 57.00 at #1 on 16 April 2026 (not visible in the README text fetched later, so unverified) — [DRB README](https://github.com/Ayanami0730/deep_research_bench)
- 21 Oct 2026 snapshot of the GPT-5.5-judged board, as republished by a vendor that is itself #1 (treat with caution): CellCog Max 56.72 (Comp 57.06 / Insight 57.67 / Instr 56.58 / Read 53.81); ATH-Voicepica DeepResearch 55.99; SPIA-DeepResearch-V2 55.85; Beane Harness 55.37; Deep Cove Research 55.29; SPIA DeepResearch 55.12; WhaleCloud DocChain 54.78; Deep Dog 2 54.32; Bodhi 54.07; Lunon 53.51; Dalpha DeepResearch 53.10; Sourcery 51.17; Infosys MARS 51.12; Gemini 2.5 Pro Deep Research 49.98; OpenAI Deep Research 47.84; Perplexity Research 43.05; Grok Deeper Search 41.22 — [CellCog benchmarks page](https://cellcog.ai/benchmarks)
- Research-paper comparison table (VeriTrace, arXiv May 2026; judge not named in the text read, presumably the legacy Gemini judge): LangChain Open Deep Research (GPT-5) 50.60 overall but citation accuracy only 34.74% with 22.44 effective citations; WebWeaver (Qwen3-235B) 50.62 with 78.25% / 166.73; RhinoInsight (Gemini-2.5-Pro) 50.92; FS-Researcher (Claude Sonnet 4.5) 53.94 with 76.17% / 139.91; VeriTrace (DeepSeek config) 55.77 with 73.28% / 235.66; Gemini-2.5-Pro DR 49.71; OpenAI DR 46.45; Claude DeepResearch 45.00; Kimi-Researcher 44.64; Doubao 44.34 — [VeriTrace paper](https://arxiv.org/html/2605.26081)

**DeepResearch Bench II — % of binary rubrics passed (paper table; Gemini-2.5-Pro judge; early 2026)**
- OpenAI o3 Deep Research 45.40 total (Info Recall 39.98 / Analysis 49.85 / Presentation 89.16); Gemini-3-Pro Deep Research 44.60 (39.09 / 48.94 / 91.85); Gemini-2.5-Pro DR 41.98; Doubao DR 40.99; Qwen3-Max DR 39.25; Grok Deep Search 39.23; Perplexity Research 38.58; Tongyi Deep Research (open-weights) 29.89 (22.95 / 35.89 / 86.13) — [DRB II paper](https://arxiv.org/html/2601.08536)
- A vendor GitHub page claims 61.01 on DRB II with "official verification" dated 10 June 2026 (unverified against the official board) — [Dalpha-DeepResearch repo](https://github.com/dalphakr/Dalpha-DeepResearch)

**LiveResearchBench / DeepEval (paper, late 2025) [OLD] — average of Presentation, Fact/Logic consistency, Coverage, Citation association**
- Open Deep Research (GPT-5 backbone) 73.7; GPT-5 single agent with search 73.1; Deerflow+ (GPT-5) 72.9; Grok-4 Heavy DR 72.3; Grok-4 DR 69.4; GPT-5-mini 67.7; Perplexity Sonar DR 67.1; Gemini DR 66.4; Manus 66.3; o3 Deep Research 62.9 (coverage 85.0 but citation association 30.9); Claude 4.1 Opus 61.8 — [LiveResearchBench paper](https://arxiv.org/html/2510.14240v4)
- Family averages: multi-agent deep research 69.5 vs single-agent web search 62.8; on analysis depth only Deerflow+ and Gemini Deep Research beat the Open Deep Research baseline in win rate — [LiveResearchBench paper](https://arxiv.org/html/2510.14240v4)

**ResearchRubrics (Nov 2025) [OLD] — rubric compliance, ternary / binary**
- Gemini DR 0.677 / 0.615; OpenAI DR 0.664 / 0.597; Perplexity DR 0.566 / 0.487; no system above 70% — [ResearchRubrics paper](https://arxiv.org/html/2511.07685v1)

**MiroEval (March 2026) — text-only overall (Synthesis / Factuality / Process)**
- MiroThinker-H1 77.5 (76.7 / 81.1 / 74.7); OpenAI Deep Research 76.7 (73.8 / 83.3 / 73.1); MiroThinker-1.7 75.5; Gemini-3.1-Pro 69.9; Kimi-K2.5 68.4 (synthesis 75.7 but factuality 65.4); Claude-Opus-4.6 67.7; Manus-1.6-Max 64.0; Grok 60.2 — [MiroEval paper](https://arxiv.org/html/2603.28407v1)

**FutureSearch Deep Research Bench (official board, last updated 10 June 2026) — score, $ per task**
- Opus 4.6 (high) 0.553, $0.53; Sonnet 4.6 (high) 0.549, $0.46; Opus 4.5 (high) 0.548, $0.46; GPT-5.5 (high) 0.540, $0.36; Opus 4.6 (low) 0.514, $0.24; Gemini 3 Flash (low) 0.498, $0.10; Opus 4.8 (high) 0.502, $0.35 — [FutureSearch DRB](https://drb.futuresearch.ai/)

**BrowseComp (short-answer browsing; mostly vendor-reported; aggregators disagree)**
- Aggregator snapshot 23 Nov 2026: Atria Dawn Preview 92.5%, GPT-5.6 Sol 92.2%, Kimi K3.1 Pro 92.1% (lab-reported entries) — [BenchLM BrowseComp](https://benchlm.ai/benchmarks/browsecomp)
- Other aggregator figures from the same search: Claude Opus 5 90.8%, GPT-5.5 Pro 90.1%, Claude Fable 5 87.4%, Gemini 3.1 Pro 85.9% — [llm-stats BrowseComp](https://llm-stats.com/benchmarks/browsecomp); configurations (effort, context, best-of-N) differ, and at least one aggregator still shows a stale 83.4% leader — [CodeSOTA BrowseComp](https://www.codesota.com/benchmark/browsecomp)
- BrowseComp-Plus paper (Aug 2025) [OLD]: Search-R1 + BM25 3.86%; GPT-5 55.9%; GPT-5 + Qwen3-Embedding-8B 70.1% with fewer search calls — [BrowseComp-Plus paper](https://arxiv.org/abs/2508.06600). Aggregators list a 55.2% entry (Oct–Nov 2026) and a 0.61 top score from a different harness — [BenchLM BrowseComp-Plus](https://benchlm.ai/benchmarks/browsecomp-plus), [benchmarklist](https://benchmarklist.com/benchmarks/browsecomp_plus/)

**Open-weights search agents (self-reported, late 2025) [OLD]**
- Tongyi DeepResearch (30B-A3B): HLE 32.9, BrowseComp 43.4, GAIA 70.9, xbench-DeepSearch 75.0; in the same table OpenAI Deep Research: HLE 26.6, BrowseComp 51.5, GAIA 67.4 — [Tongyi DeepResearch Technical Report](https://arxiv.org/pdf/2510.24701)
- LiteResearcher (4B) reports 78.0% on xbench-DeepSearch vs GPT-5-high 77.8% — [LiteResearcher paper](https://arxiv.org/pdf/2604.17931)

**GAIA / HLE with search (low confidence)**
- GAIA: aggregator of provider self-reports shows a 95.1% leader (6 Oct 2026) — [BenchLM GAIA](https://benchlm.ai/benchmarks/gaia); a vendor blog claims 93.36% on the private test set (screenshot 23 June 2026) — [CustomGPT.ai](https://customgpt.ai/gaia-state-of-the-art-agent-harness/); independent harness board: [HAL GAIA](https://hal.cs.princeton.edu/gaia)
- HLE with search: OpenRouter's page lists search-enabled runs of 75.3% (Claude Opus 5 high, 1-turn search budget) and 77.4% (25-turn configuration), undated — [OpenRouter HLE](https://openrouter.ai/benchmarks/hle)

**Mind2Web 2 (mid-2025) [OLD]**
- Best system, OpenAI Deep Research, reached about 50–70% of human performance in roughly half the time — [Mind2Web 2 paper](https://arxiv.org/abs/2506.21506)

### Inferences
- The scaffold now matters more than the product brand on RACE: a dozen independent harnesses sit 5–9 points above the stock Gemini/OpenAI Deep Research entries. However the stock entries are old product versions that were never re-submitted, so the gap overstates the advantage over current commercial products.
- RACE is compressed: the spread between #1 and a mid-2025 commercial product is ~9 points; differences under ~1 point (most of the top 10) are probably within judge noise (VeriTrace reports ±0.31 on its own run-to-run overall score).
- Open-source scaffold + frontier model is competitive on report quality (Open Deep Research + GPT-5 topped LiveResearchBench's average and scored ~50.6 on RACE), but its citation grounding was poor in the VeriTrace table (34.74% accuracy). An independent pipeline should therefore track citation accuracy separately rather than assume a good RACE score implies grounded text.
- Tongyi DeepResearch illustrates the opposite profile: strong on short-answer browsing for its size, last on DRB II report rubrics (29.89) — browsing skill does not transfer automatically to report quality.
- Browsing benchmarks are approaching saturation at the frontier (BrowseComp ~90%+, GAIA ~93–95% claimed), so they no longer discriminate much between top systems; report-rubric benchmarks (DRB II <50%, ResearchRubrics <70%, DeepScholar <31%) still have large headroom.

### Gaps
- The official DRB I HF leaderboard (muset-ai/DeepResearch-Bench-Leaderboard) and the official DRB II board could not be read directly; the latest full DRB I table is a vendor-republished snapshot (21 Oct 2026). No November 2026 snapshot was obtained.
- No verified RACE/FACT score for GPT Researcher or the STORM family under either judge was found in this pass; they are absent from the tables read. STORM-style systems appear only as baselines in older papers.
- No 2026 results for current flagship commercial deep research products (latest ChatGPT, Gemini, Claude, Perplexity research modes) on DRB I under the GPT-5.5 judge were found; vendors do not appear to report this benchmark in launch posts (not confirmed either way).
- The official BrowseComp-Plus, GAIA and HLE leaderboards were not read; all Nov 2026 browsing numbers come from aggregators and vendor self-reports.
- Deep Research Comparator has no published ongoing leaderboard that I could find; only the 2025 pilot study.

## 3. Report-quality metrics, LLM-as-judge designs, agreement with humans, and judge biases

### Takeaway
The converged metric set is: coverage/comprehensiveness, insight/analysis depth, instruction following, readability/presentation, citation accuracy (precision of claim–source support) and effective citations (volume of supported claims), increasingly joined by claim-level factuality and process traceability. Well-designed judges reach roughly human-level pairwise agreement (~70–72% vs ~68–69% human–human on RACE; 0.72–0.76 F1 on binary rubrics), but only when the protocol is decomposed (binary checklists, reference-relative or pairwise scoring); holistic scores, long inputs and stylistic flourish are where judges fail.

### Cited Findings
- RACE vs humans (50 Chinese tasks × 4 agents, 3 experts each): pairwise agreement rate 71.33% for full RACE vs 58.89% for a vanilla judge prompt; human inter-annotator agreement 68.44% — [DRB paper](https://arxiv.org/html/2506.11763)
- 2026 re-validation of judges on 200 articles: GPT-5.5 71.82 overall (PAR 73.00), Gemini-3.1-Pro 70.58, Claude-Opus-4-7 70.11, against a human inter-annotator baseline of 68.78% — [DRB README](https://github.com/Ayanami0730/deep_research_bench)
- FACT judge: Gemini-2.5-Flash matched human labels on 96% of "support" and 92% of "not support" pairs (100-pair sample) — [DRB paper](https://arxiv.org/html/2506.11763)
- Binary rubric grading agrees with humans much better than graded scales: Macro F1 0.72–0.76 binary vs ~0.53–0.57 ternary (≈20-point gain) — [ResearchRubrics paper](https://arxiv.org/html/2511.07685v1); DRB II binary rubric judging reaches 91.75% accuracy vs humans — [DRB II paper](https://arxiv.org/html/2601.08536)
- Single 0–10 holistic ratings reached <60% human agreement; protocol-per-dimension (checklist / pointwise-deduction / pairwise) reached 82–98% — [LiveResearchBench paper](https://arxiv.org/html/2510.14240v4)
- Judge model choice is not monotonic in model strength: in LiveResearchBench's pilot Gemini 2.5 Pro aligned best, GPT-5 second, Claude 4 Sonnet inconsistently — [LiveResearchBench paper](https://arxiv.org/html/2510.14240v4); in LongJudgeBench stronger general models did not always judge long-form better — [LongJudgeBench paper](https://arxiv.org/html/2606.01629v1)
- LongJudgeBench (June 2026; 1,944 instances, average ~9,250 tokens per output, deep research among five scenarios): mean judge accuracy across 32 model–setting combinations 0.5627 against a 0.5 random pairwise baseline; only 12 exceed 0.60. The real-deep-research scenario is the hardest (average accuracy 0.4393; best 0.5710 with a rubric; Spearman with humans mostly 0.2–0.4). Rubrics help (e.g. 0.5500 → 0.7133 on DR-Bench for one judge) but "are not always sufficient" — [LongJudgeBench paper](https://arxiv.org/html/2606.01629v1)
- Superficial-coverage bias: a ~12K-token report with little treatment of the core question got 9.26 from the judge vs 5.87 from humans — [LongJudgeBench paper](https://arxiv.org/html/2606.01629v1)
- Position bias in pairwise long-form judging: inconsistency rates from 10.6% to 78.7% depending on judge — [LongJudgeBench paper](https://arxiv.org/html/2606.01629v1); LiveResearchBench mitigates it with position-swap averaging — [LiveResearchBench paper](https://arxiv.org/html/2510.14240v4)
- Length: judge verbosity ratings tracked raw length at r = .87 vs .44 for human raters — [arXiv 2606.09843](https://arxiv.org/pdf/2606.09843); report length correlates only moderately with rubric score (r ≈ 0.20–0.28) for Gemini/ChatGPT deep research (average lengths ~7,500 / ~6,300 / ~1,800 words for Gemini / ChatGPT / Perplexity) — [ResearchRubrics paper](https://arxiv.org/html/2511.07685v1); "longer reports aren't consistently better" and length is inflated by citation formatting — [LiveResearchBench paper](https://arxiv.org/html/2510.14240v4)
- Style bias was the dominant bias in one 2026 judge study, far exceeding position bias; debiasing helped but was model-dependent — [arXiv 2604.23178](https://arxiv.org/html/2604.23178)
- Self-preference: judges' preference for their own outputs is more pronounced when outputs overlap less with human-written references — [arXiv 2602.07673](https://arxiv.org/pdf/2602.07673v1)
- Citation quantity and accuracy trade off: Gemini DR 111 citations at 81% accuracy vs Perplexity 31 at 90% — [ResearchRubrics paper](https://arxiv.org/html/2511.07685v1); unsupported claims are the largest citation-error class (e.g. 43.8–68.4 unsupported claims per market-analysis report across GPT-5, Grok-4 DR, Open Deep Research) — [LiveResearchBench paper](https://arxiv.org/html/2510.14240v4)
- Where systems fail: implicit requirements and synthesis account for 45–50% of rubric failures, while explicit retrieval and communication quality fail <20% of the time — [ResearchRubrics paper](https://arxiv.org/html/2511.07685v1); Presentation scores 75–92 while Info Recall is 23–40 and Analysis 36–52 — [DRB II paper](https://arxiv.org/html/2601.08536); Specificity is the lowest synthesis sub-metric for nearly every system — [MiroEval paper](https://arxiv.org/html/2603.28407v1)

### Inferences
- A robust home-grown judge should: (1) use binary, concrete criteria rather than 1–10 scales; (2) score against a fixed reference or baseline article (relative/pairwise) with position swap; (3) use a judge from a different model family than the writer to limit self-preference; (4) report length alongside every score and compare at matched length; (5) be validated once against ~20–50 of the developer's own blind pairwise judgments before being trusted.
- Readability/presentation is the dimension LLM pipelines already pass; the discriminating dimensions are information recall, insight/analysis, specificity and claim support. Word count and source count (the developer's current metrics) correspond to none of the discriminating dimensions; "effective citations" (supported claim–URL pairs) is the grounded replacement for raw source count.
- Judge agreement numbers (~70% pairwise) mean single-article comparisons are noisy; decisions should rest on a fixed set of tasks (tens of topics), not on one article.

### Gaps
- No study was found that measures judge bias specifically toward narrative vs analytical style in research reports.
- LongJudgeBench did not test self-preference or style bias directly; the length-bias evidence is mixed (dataset-specific) rather than a clean effect size.
- Human agreement for DeepEval's citation-accuracy agentic judge is not stated in the text read.

## 4. Is there any benchmark or metric for NARRATIVE quality, readability or engagement of long articles?

### Takeaway
No benchmark was found that evaluates research-grounded narrative longreads; narrative quality is measured only in adjacent creative/general-writing benchmarks (EQ-Bench Creative Writing v3 and Longform, arena.ai creative-writing votes, Surge's Hemingway-bench, WritingBench), and these disagree sharply with each other. The strongest evidence is that automated judges reward surface literary flourish that expert human writers penalise, so blind pairwise human preference remains the reference method, with slop/repetition/degradation counters as cheap automatic proxies.

### Cited Findings
- EQ-Bench Longform Creative Writing: model plans, revises the plan, then writes 8 chapters of ~1,000 words; judged by Claude Sonnet 4.6 on a 14-criterion rubric (0–100); side metrics that do not affect the score: Slop (frequency of overused LLM phrases per chapter, lower is better), Repetition (n-gram reuse across outputs), Degradation (drop in quality from first to last chapter); penalty for overuse of very short single-sentence paragraphs; "Forced Poetry/Metaphor" criterion up-weighted because the judge struggles to detect incoherent metaphor — [EQ-Bench Longform](https://eqbench.com/creative_writing_longform.html)
- EQ-Bench Creative Writing v3: 32 prompts × 3 iterations; rubric judge plus pairwise judge feeding an Elo solver; the site states scores "should only ever be interpreted as a rough guide of writing ability"; top Elo entries (undated snapshot reported 31 Aug 2026): claude-opus-5 2116.1, kimi-k3 2070.8, GLM-5.3 2062.4, gpt-5.6-sol 1964.1, claude-fable-5 1933.2 — [Digital Applied comparison](https://www.digitalapplied.com/blog/which-ai-model-writes-best-leaderboards-disagree)
- arena.ai Creative Writing (human blind votes, Bradley-Terry; snapshot 27 Aug 2026, 1,214,472 votes, 393 models): #1 claude-fable-5 1505±9, #2 claude-opus-4-6-high 1500±7, #4 claude-opus-4-7-high 1489±7, #5 gemini-3-pro 1483±8, #10 claude-opus-5-high 1471±9, #23 kimi-k3-max 1458±11. A style-control option models length and markdown formatting as separate variables — [Digital Applied comparison](https://www.digitalapplied.com/blog/which-ai-model-writes-best-leaderboards-disagree)
- The two boards nearly invert each other (EQ-Bench #1 is arena #10; EQ-Bench #2 is arena #23; arena #1 is EQ-Bench #6); within EQ-Bench a model with near-identical rubric score had 272 lower Elo while producing ~2.2× longer outputs — [Digital Applied comparison](https://www.digitalapplied.com/blog/which-ai-model-writes-best-leaderboards-disagree)
- Hemingway-bench (Surge AI): blind pairwise comparisons by expert writers (screenwriters, speechwriters, copyeditors etc.), 5,000+ comparisons, holistic score plus eight sub-dimensions (Implicit Intent, Creativity, Writing Quality, Truthfulness, Coherence, Instruction Following, Verbosity, Humor); top three Gemini 3 Flash, Gemini 3 Pro, Claude Opus 4.5 (page shows dates 4 Feb 2026 and 21 Oct 2026; numeric scores only in an image) — [Hemingway-bench](https://surgehq.ai/blog/hemingway-bench-ai-writing-leaderboard)
- Surge's analysis: EQ-Bench's Claude-based autograder agreed with expert writers only 43% of the time and preferred an overwritten response experts called "excessive to the point of parody"; arena-style quick votes favour polished formatting and confident first impressions and miss continuity errors. Expert-identified failure modes: overwrought metaphor and symbolism, ignoring details of the prompt, self-contradiction, losing track of details in long pieces, verbosity and generic phrasing — [Hemingway-bench](https://surgehq.ai/blog/hemingway-bench-ai-writing-leaderboard) (vendor of human-evaluation services; has a commercial interest in this conclusion)
- WritingBench (Alibaba et al., NeurIPS 2025 D&B): 1,239 queries, 6 domains, 100 subdomains (academic, finance, politics/law, literature/art, education, advertising); 5 instance-specific criteria generated per query; a fine-tuned 7B critic model scores 1–10 on style, format, length; critic ~83% and dynamic criteria ~87% agreement with humans vs 58–67% for static criteria; models are strongest on style and weakest on length control — [WritingBench paper](https://arxiv.org/abs/2503.05244); code at [X-PLUG/WritingBench](https://github.com/X-PLUG/WritingBench)
- Other writing boards seen but not read: Lech Mazur's writing benchmark — [lechmazur/writing](https://github.com/lechmazur/writing); Every's writing benchmark — [every.to](https://every.to/benchmarks/writing-benchmark)

### Inferences
- For the developer's goal (narrative longread, not a dry report), there is nothing to "run"; the measurable proxy stack would be: (a) automatic counters borrowed from EQ-Bench Longform — slop-phrase frequency, n-gram repetition, per-section quality degradation, share of one-sentence paragraphs; (b) a pairwise LLM judge with binary narrative criteria derived from the expert-identified failure modes above (does the opening pose a concrete question, is every metaphor literal-checkable, are named details consistent across sections, is anything restated), run position-swapped against a fixed baseline article; (c) periodic blind pairwise reading by humans as ground truth.
- Because automated judges demonstrably reward ornate prose, a pipeline optimised against an LLM narrative judge alone would be expected to drift toward purple prose; the slop/metaphor counters act as a counterweight.
- The inversion between EQ-Bench and arena rankings means "which model writes best" claims should not be used to pick a writer model without the developer's own pairwise test on their article type.
- Narrative quality and factual grounding are evaluated by entirely separate communities; a combined score for "engaging and correct longread" does not exist, so it must be reported as two axes.

### Gaps
- No benchmark, paper or leaderboard for narrative/engagement quality of research-grounded non-fiction longreads was found (searched; absence of evidence, not proof of absence).
- Live EQ-Bench Longform rankings could not be read (client-rendered table); one aggregator claim of a top Elo for a specific model could not be verified and is omitted.
- No reader-engagement metric (completion rate, time-on-page) tied to LLM-generated articles was found in benchmark form.
- Hemingway-bench numeric scores and its publication date are ambiguous on the page.

## 5. What do benchmarks say about which design choices matter most?

### Takeaway
The best-supported findings are: retrieval quality and reading depth dominate short-answer accuracy; multi-agent scaffolds improve presentation and citation association on average but not consistency or coverage; process quality strongly predicts outcome quality; iterative plan revision and feedback loops add ~1–3 RACE points, mostly in Insight; and reasoning effort gives small, costly gains. Clean ablations for full-page reading vs snippets and for one-pass vs sectional writing were not found.

### Cited Findings
- Retriever quality: on a fixed corpus the same GPT-5 agent goes from 55.9% to 70.1% accuracy when the retriever is upgraded to Qwen3-Embedding-8B, with fewer search calls; a weak agent with BM25 scores 3.86% — [BrowseComp-Plus paper](https://arxiv.org/abs/2508.06600)
- Multi-agent vs single agent: multi-agent deep research systems average 69.5 vs 62.8 for single-agent web search, and lead on presentation (77.7) and citation association (61.9); but single web agents are the most factually/logically consistent (69.7 average) — [LiveResearchBench paper](https://arxiv.org/html/2510.14240v4)
- Context management limits coverage: open-source multi-agent scaffolds (Deerflow+, Open Deep Research) lagged on coverage, attributed to context/memory limits as retrieval scales past ~3,000 items — [LiveResearchBench paper](https://arxiv.org/html/2510.14240v4)
- "Deep searchers, not deep researchers": most systems collect and organise rather than analyse; only two beat a baseline on analysis depth — [LiveResearchBench paper](https://arxiv.org/html/2510.14240v4)
- Process predicts outcome: process score correlates with combined outcome at Pearson r = 0.88 across 13 systems; Analytical Depth is the most discriminative process metric; findings reach the report (up to 87.0) but report claims often cannot be traced back to the process (63.3 at best) — [MiroEval paper](https://arxiv.org/html/2603.28407v1)
- Iterative mental-model/plan revision (VeriTrace ablation on DRB I, Qwen3.5-27B backbone, full system 52.60 ± 0.31): removing deviation feedback −1.96 (and success within 90 min falls to 86/100 with 1.22× searches); removing schema revision −1.36; removing interpretive update −1.83 (with only 0.41× searches); removing graph topology −1.20; removing all four −2.81 overall (Insight −4.35), winning only 3 of 100 head-to-head — [VeriTrace paper](https://arxiv.org/html/2605.26081)
- Backbone vs scaffold: the same VeriTrace scaffold ranges from 51.96 to 55.77 depending on backbone configuration — [VeriTrace paper](https://arxiv.org/html/2605.26081)
- Verification modules: RhinoInsight reports measurable gains from a verifiable checklist module and an evidence audit module over a no-module baseline (DeepConsult) — [RhinoInsight paper](https://arxiv.org/pdf/2511.18743)
- Reasoning effort: Opus 4.6 scores 0.553 / 0.532 / 0.514 at high / medium / low effort at $0.53 / $0.36 / $0.24 per task; a cheap model (Gemini 3 Flash low, $0.10) reaches 0.498; runtime does not track score — [FutureSearch DRB](https://drb.futuresearch.ai/)
- Test-time scaling: a heavier inference variant of Tongyi DeepResearch with asymmetric verification is reported at 69% BrowseComp vs 43.4% for the base agent — [arXiv 2510.06135](https://ar5iv.labs.arxiv.org/html/2510.06135), [Tongyi report](https://arxiv.org/pdf/2510.24701)
- Reading depth (indirect evidence): agents often rely on ~25-word SERP snippets for sites that block scraping; injected misleading text is more influential in snippets and diluted (not neutralised) by full-page reading — [arXiv 2605.24245](https://arxiv.org/html/2605.24245v1). A vendor guide argues the number of sources read in full matters more than step count (opinion, not measured) — [NewsCatcher](https://www.newscatcherapi.com/blog-posts/best-deep-research-tools)
- Citation volume vs precision is a design trade-off visible across systems (Gemini DR 111 citations / 81%; Perplexity 31 / 90%) — [ResearchRubrics paper](https://arxiv.org/html/2511.07685v1)

### Inferences
- Priority order suggested by the evidence for a pipeline that already does full-page reading and cross-model critique: (1) analysis/insight and specificity (the lowest-scoring, most discriminating dimensions everywhere); (2) claim-level citation support and traceability from notes to text; (3) plan revision driven by what was actually found; (4) context management when many sources are gathered. Presentation polish has the least headroom.
- Multi-agent structure helps organisation and citation hygiene but can hurt internal consistency; a consistency/contradiction check across sections is the matching mitigation (inference from the family averages, not an ablated result).
- More searches are not automatically better: in the VeriTrace ablation one degraded variant used more searches and failed more often, another used far fewer and also lost quality — search count is an outcome of control quality, not a lever.

### Gaps
- No controlled ablation of full-page reading vs snippets on report quality was found.
- No controlled ablation of one-pass vs section-by-section writing on report quality was found (LongCat-DeepResearch and FINDER/DEFT PDFs, which may contain relevant ablations, could not be parsed).
- VeriTrace per-dimension ablation table and cost appendix were not in the text read; RhinoInsight numbers were not extracted.
- Multi-agent vs single-agent evidence is observational across different products and backbones, not a same-backbone ablation.

## 6. Practical cost and which evals are easy to run locally

### Takeaway
Judge-side cost is small: on the order of $0.1–0.5 per report for RACE-style or rubric-based judging, i.e. tens of dollars for a full 100-task benchmark; the expensive part is generating 100+ reports with the pipeline under test. DeepResearch Bench I and II, ResearchRubrics, DeepScholar-Bench, MiroEval, WritingBench and the EQ-Bench creative-writing harness all publish data and judge code and can be run locally with API keys.

### Cited Findings
- DRB I RACE judging cost per query in the original paper: Gemini 2.5 Pro ≈ $0.13, o4-mini ≈ $0.04 (71.63 agreement score vs 72.56 for Gemini), o3 ≈ $0.37, Claude 3.7 Sonnet ≈ $0.47 — [DRB paper](https://arxiv.org/html/2506.11763) [OLD prices/judges; the current official judge is GPT-5.5, for which no cost figure is published in the README]
- DRB I local run: Python 3.9+, OpenRouter or OpenAI key, Jina key for FACT; write outputs as JSONL (`id`, `prompt`, `article`) for the 100 prompts in `data/prompt_data/query.jsonl`, run `run_benchmark.sh`; judge models overridable via `RACE_MODEL`, `CLEAN_MODEL`, `FACT_MODEL` env vars; official leaderboard entries require emailing materials — [DRB README](https://github.com/Ayanami0730/deep_research_bench)
- DRB II evaluation cost ≈ $0.25 per task at batch size 50 (≈ $0.48 at batch size 10), i.e. roughly $33 for 132 tasks; rubrics and scripts are public — [DRB II paper](https://arxiv.org/html/2601.08536), [DRB II repo](https://github.com/imlrz/DeepResearch-Bench-II)
- ResearchRubrics prompts, rubrics and evaluation code are released — [Scale ResearchRubrics](https://scale.com/research/researchrubrics)
- DeepScholar-Bench code and data are public — [DeepScholar-Bench](https://arxiv.org/abs/2508.20033); MiroEval repo is public — [MiroEval paper](https://arxiv.org/html/2603.28407v1); DRBench code/data public — [DRBench](https://arxiv.org/abs/2510.00172); Deep Research Comparator platform is open source — [Deep Research Comparator](https://arxiv.org/html/2507.05495v2)
- DeepResearchGym offers a free-for-research reproducible search API over ClueWeb22/FineWeb, removing search-API cost and drift from repeated evals — [DeepResearchGym](https://arxiv.org/abs/2505.19253)
- BrowseComp-Plus ships a fixed corpus so runs need no live search API — [BrowseComp-Plus repo](https://github.com/texttron/BrowseComp-Plus)
- Agent-side cost reference for short-answer research tasks: $0.05–0.55 per task depending on model and effort (Feb–Mar 2026) — [FutureSearch cost analysis](https://futuresearch.ai/blog/cost-of-deep-research/)
- EQ-Bench creative-writing harness (including slop scoring) is open source — [EQ-bench/creative-writing-bench](https://github.com/EQ-bench/creative-writing-bench); WritingBench provides queries, criteria and a 7B critic model that can run locally — [X-PLUG/WritingBench](https://github.com/X-PLUG/WritingBench)

### Inferences
- Realistic adoption ladder for an independent developer who currently tracks only word count, source count and manual reading:
  1. Zero-cost counters per article: supported-claim count and citation accuracy on a sample (FACT-style: extract claim–URL pairs, fetch page, ask a cheap judge "supported?"), share of uncited factual sentences, dead/irrelevant URL count, slop-phrase rate, n-gram repetition, first-vs-last-section quality drop.
  2. A fixed private regression set of ~10–20 of the developer's own topics, with a frozen baseline article per topic; RACE-style relative scoring or position-swapped pairwise judging against the baseline with a judge from a different model family than the writer.
  3. Binary rubrics per topic (DRB II / ResearchRubrics style): 20–40 "must contain fact X / must explain Y / must compare Z" items written once per topic; pass rate is the most human-aligned automatic measure of recall and analysis.
  4. A 20–30 task English subset of DRB I for an externally comparable RACE number (judge cost a few dollars; main cost is generating the reports). The number is comparable to the public board only with the same judge (GPT-5.5) and pipeline version, and only approximately on a subset.
  5. Occasional blind pairwise human reading (the developer plus a few readers) as the only trustworthy check of narrative quality, also used to calibrate the LLM narrative judge.
- DRB I tasks ask for analytical reports; scoring a deliberately narrative longread on RACE will measure coverage/insight fairly but its "readability" dimension rewards report structure, not storytelling, so a narrative style may be neutral or slightly penalised there (inference; not tested in any source).
- Because half of DRB I is Chinese, an English- or Russian-language pipeline would run the 50 English tasks only.

### Gaps
- No published cost figure for the current GPT-5.5-judged DRB I pipeline; the $0.13/query figure is for the retired Gemini judge.
- Costs of running ResearchRubrics, LiveResearchBench DeepEval (including its web-access citation judge) and MiroEval were not reported in the text read; the agentic citation/factuality judges are likely the most expensive components (not quantified).
- LiveResearchBench dataset availability was conditional on institutional approval at the time of the paper version read; current status not verified.
- Whether any of these benchmarks support Russian-language reports was not found; DRB I is English/Chinese only.

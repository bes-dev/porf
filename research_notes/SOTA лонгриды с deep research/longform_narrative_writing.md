# SOTA methods for LLM generation of long-form narrative articles (state as of November 2026)

Reading notes on reliability:
- Research date: 2026-11-29. Each finding carries the date of its source.
- "(abstract only)" means I read only the arXiv abstract page; "(search snippet)" means I saw only a search-engine summary and did not open the paper. Those items are leads, not verified results.
- Almost all benchmark numbers are self-reported by the papers' authors. I found no independent replications for any of them.
- The pipeline under review ("ours") = ~400-word sections written sequentially, each seeing the last 300 characters of the previous section + narrative plan + anti-pattern list, then a cross-model review-and-patch cycle.

## 1. Long-form generation research 2024–2026: which architectures work and what evaluations say

### Takeaway
The field has moved from "chunk because the model cannot write long" (AgentWrite, 2024) to three competing lines: training models to write long in one pass (LongWriter-Zero, RL, ICLR 2026 oral), structured plan → write → refine agents (SuperWriter, CogWriter, GEIS), and draft-centric iterative refinement (TTD-DR). Planning is the one component with consistent positive evidence; no architecture dominates across granularities, and nearly every evaluation is on expository, academic or fiction text, not narrative non-fiction.

### Cited Findings

Plan-then-write vs direct generation
- LongEval (v2 dated 7 Mar 2025): plan-based generation beat direct generation clearly on arXiv-style papers; overall scores rose from about 60 to 82–86 (GPT-4o 61 → 82, Qwen 60 → 86). Direct outputs were shorter and more redundant; length score for direct GPT-4o was 21 vs roughly 93–98 with a plan. Tested on 2024-era models only, and the direct-vs-plan comparison was run on the arXiv domain only. — [LongEval](https://arxiv.org/html/2502.19103)
- LongEval also notes that when writing long texts models tend to treat each section as independent, which causes redundancy (search snippet). — [LongEval](https://arxiv.org/pdf/2502.19103)
- LongWriter / AgentWrite (Aug 2024, older): generating sections serially with earlier sections passed back as context gave coherence and quality "far superior" to parallel section generation (search snippet; pre-2025 result on GPT-4o-era models). — [LongWriter](https://arxiv.org/pdf/2408.07055)
- STORM (Feb 2024, older) generates sections in parallel and then has the model remove repeated information from the concatenated draft (search snippet). — [STORM](https://arxiv.org/pdf/2402.14207)
- RAPID (Mar 2025) writes section by section in a planned order; its ablation removes planning and writes sections in parallel, and the authors report planning improved consistency. They state that coherence across sections remains hard because of inter-section dependencies (search snippet). — [RAPID](https://arxiv.org/pdf/2503.00751)
- A Google paper (Oct 2024, older) argues that fine-tuning a model to produce the plan and the whole document in a single turn can improve coherence; this depends on training and does not transfer directly to off-the-shelf API models (search snippet). — [Integrating Planning into Single-Turn Long-Form Text Generation](https://arxiv.org/pdf/2410.06203)

Trained long-output models
- LongWriter-Zero (submitted 23 Jun 2025, v3 8 Apr 2026, ICLR 2026 oral): RL from a base model (Qwen2.5-32B) with no synthetic SFT data; reward models target length control, writing quality and structural formatting; the method "encourages reasoning for planning and refinement during writing". Authors report state of the art on WritingBench and Arena-Write and claim it surpasses 100B+ models including DeepSeek R1 and Qwen3-235B (abstract only; no tables read). — [LongWriter-Zero](https://arxiv.org/abs/2506.18841)
- The model card says it generates coherent passages over 10,000 tokens (search snippet). — [THU-KEG/LongWriter-Zero-32B](https://huggingface.co/THU-KEG/LongWriter-Zero-32B)
- SH-PRM, "Breaking the Long Horizon" (submitted 20 Nov 2026, under review at AAAI 2027): argues that scoring a whole document with one outcome-level reward gives delayed, coarse supervision. It splits long outputs into semantically defined segments, each generated with the preceding text as context and rewarded on adherence, coherence and relevance. Authors report it consistently beats outcome-level supervision and inference-time baselines across several LLMs and two benchmarks (abstract only; no numbers on the page). — [SH-PRM](https://arxiv.org/abs/2611.27348)

Agentic plan → write → refine
- SuperWriter (arXiv Jun 2025, ACL Findings 2026): Planning–Writing–Refining agent workflow that injects intermediate thinking steps, plus a SuperWriter-LM trained on stage-segmented data (search snippet; the PDF could not be parsed, so I have no ablation numbers). — [SuperWriter](https://aclanthology.org/2026.findings-acl.428/)
- CogWriter (Feb 2025): training-free, based on cognitive writing theory, with a planning agent that decomposes requirements into subtasks. With a Qwen2.5-14B backbone the authors report beating GPT-4o by 22% on complex instruction-completion accuracy on LongGenBench and reliably producing 10,000+ word texts (search snippet). — [CogWriter](https://arxiv.org/abs/2502.12568)
- Multi-framework outline comparison (13 Aug 2026, single author): compares seven long-form frameworks at single-chapter, multi-chapter and whole-book granularity. No framework dominates; performance depends on how a framework's native output form matches the target granularity. SuperWriter ranks first in length-constrained single-chapter mode but the advantage degrades in whole-book mode. Outline-side and writing-side rankings correlate only moderately. The abstract also states that even 70B models show length collapse at 16k-token outputs and multi-chapter stories show attribute drift (abstract only; writing-side evaluation covered only a subset). — [A Multi-Framework Comparison of Outline Stages](https://arxiv.org/abs/2608.26177)
- GEIS (13 Jul 2026): a loop of declarative "skills" for Wikipedia-style articles; the writing skill runs Request → Plan → Draft → Audit → Refine → Deliver, with a pairwise evaluation skill and a rule-level improvement skill that turns recurring evaluator findings into permanent patches to the writing skill. On 20 Wikipedia Featured Article topics it scored 8.0 points above the harness's default writer on a 100-point rubric, and the patched writing skill raised the average from 82.90 to 86.95 with 17 of 20 topics improving (abstract page; models not named, a single before/after patch comparison). — [GEIS](https://arxiv.org/abs/2607.11503)
- ConWriter (2026, fiction): scene-level incremental writing with structured narrative memory and explicit checks that each scene satisfies the evolving narrative state; argues prior work optimised global coherence or length rather than verifying state transitions (search snippet). — [ConWriter](https://arxiv.org/pdf/2608.05169)

Draft-centric iterative refinement
- TTD-DR, "Deep Researcher with Test-Time Diffusion" (Google, 21 Jul 2025): starts from a preliminary draft that acts as an updatable skeleton steering the research, then refines it by "denoising with retrieval", plus component-wise self-evolution of each workflow step. Reported win rates on long-form report generation of 69.1% and 74.5% against OpenAI Deep Research on two datasets; built with Gemini 2.5 Pro (search snippets from the Google blog and VentureBeat; self-reported). — [arXiv 2507.16075](https://arxiv.org/abs/2507.16075); [Google Research blog](https://research.google/blog/deep-researcher-with-test-time-diffusion/); [VentureBeat](https://venturebeat.com/ai/googles-new-diffusion-ai-agent-mimics-human-writing-to-improve-enterprise-research)

Survey-generation systems
- SurveyForge (Mar 2025, ACL 2025) builds outlines from the structure of human-written surveys plus retrieved papers and reports beating AutoSurvey; it introduces SurveyBench with 100 human-written surveys (search snippet). — [SurveyForge](https://arxiv.org/abs/2503.04629v1)
- SurveyX (Feb 2025) self-reports gains of 0.259 in content quality and 1.76 in citation quality over prior systems (search snippet). — [SurveyX](https://arxiv.org/html/2502.14776v1)
- Structural difference: SurveyX generates headings sequentially from attribute-tree templates; AutoSurvey and SurveyForge generate subsections in parallel (search snippet). — [SGSimEval](https://arxiv.org/html/2508.11310v1)
- Evaluation frameworks multiplied in 2025–2026 (SGSimEval, SurveyEval Dec 2025, SurveyBench Oct 2025, DeepSurvey-Bench and SurveyLens 2026); newer entrants named in them include AutoSurvey2, LLMxMapReduce-V2 and SciSage (search snippet; results not checked). — [SurveyEval](https://arxiv.org/html/2512.02763); [SurveyBench](https://arxiv.org/html/2510.03120v1)

### Inferences
- Explicit planning is the only component every line of work keeps, and the only one with a large measured effect (LongEval). Our narrative plan is the right investment; the evidence that outline and writing quality correlate only moderately suggests evaluating the plan separately from the prose.
- The serial-vs-parallel evidence (LongWriter 2024, RAPID 2025, LongEval's redundancy finding) says the amount of prior text each section sees matters. A 300-character tail is closer to the "parallel" condition than to the "serial with full context" condition those papers found better, so our setup likely reproduces the cross-section redundancy and drift they describe. This is an inference; no paper tested a 300-character window.
- TTD-DR and GEIS both shift the unit of work from "section" to "whole draft that is repeatedly revised". GEIS's rule-level patching (recurring review findings become permanent writer instructions) is a concrete mechanism our review cycle could feed.
- Survey-generation systems optimise coverage, structure and citation accuracy. Nothing in them addresses narrative, so they are weak guides for a longread writer beyond outline construction.

### Gaps
- I could not read SuperWriter's or LongWriter-Zero's tables, so their ablations (what each stage contributes) are unverified.
- No paper I found compares these architectures on 2026 frontier API models; most use Qwen2.5 or GPT-4o-era backbones.
- OmniThink, LongWriter-V, DOC/Re3/RecurrentGPT lineage: not researched within the call budget; no 2026 follow-up surfaced in the searches.
- No architecture comparison exists for narrative non-fiction at 3,000–10,000 words.

## 2. Has the per-call length limit been lifted? Chunked writing vs whole-article drafting

### Takeaway
Output caps are no longer the constraint: secondary 2026 roundups put frontier models at about 128K output tokens with 1M-token context, so a 10,000-word article fits in one call many times over. Whether a single pass is better for coherence than section-by-section writing is unsettled; I found no controlled comparison on 2026 frontier models, and the published evidence for length-following failure and long-output collapse comes from older or open-weight models.

### Cited Findings
- A 2026 roundup lists Claude Fable 5, Opus 4.6–4.8 and GPT-5.4/5.5 at 128K output tokens; an October 2026 comparison says most current models stop at 128K output (search snippets from secondary aggregators; not checked against vendor docs). — [nhimg.org](https://nhimg.org/frontier-ai-models-compared); [maximem.ai](https://www.maximem.ai/blog/llm-context-window-sizes-2026)
- Sources conflict on Gemini: a Gemini 3.1 Pro card is cited at 64K output; a Google blog post is cited as raising Gemini 4 output to 1M tokens; another comparison lists 65,536 tokens per streaming segment (search snippets; unresolved). — [Google blog](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-4-argon/); [refontelearning.com](https://www.refontelearning.com/blog/llm-context-window-race)
- LongEval (Mar 2025, 2024-era models): length-following is near perfect below about 400 words, deteriorates significantly above 1,000 words, and most models drop below 0.4 once the requested length exceeds 4,000 words. Larger models follow length better. — [LongEval](https://arxiv.org/html/2502.19103)
- An August 2026 paper states that even 70B-parameter models show length collapse at 16k-token outputs (abstract only; open-weight models, not frontier APIs). — [Multi-Framework Comparison](https://arxiv.org/abs/2608.26177)
- EQ-Bench Longform runs about 8,000 words across eight chapters and measures sustained quality and degradation; a secondary wiki describes coherence collapse as the most consistent failure mode (search snippet; secondary source). — [aiwiki.ai](https://www.aiwiki.ai/wiki/longform_creative_writing)
- GEIS (Jul 2026) argues that a single autoregressive pass has no explicit mid-course quality gate (search snippet). — [GEIS](https://arxiv.org/pdf/2607.11503)
- Practitioner posts still recommend sectioning: one proposes a brief per H2, separate section generation, then a short stitch pass for transitions and duplicate phrasing; another argues early constraints lose influence as output grows. These name Claude Sonnet and GPT-4o-era models and report no measurements (search snippets). — [DEV Community](https://dev.to/lukasz_blania_4b7d226fa2a/per-section-briefs-how-to-stop-ai-agents-losing-the-plot-at-2000-words-431o); [link-assistant.com](https://www.link-assistant.com/news/ai-content-creation.html)

### Inferences
- The original justification for chunking (the model physically cannot emit the text) is obsolete for frontier API models. The remaining justifications are length control, a quality gate between sections, and cost of retries.
- The research trend (serial with full prior context beats parallel; draft-level refinement; segment-level supervision with preceding text as context) points to a middle position: keep sections as the unit of planning and length control, but give each writer call the whole article so far (or draft the whole article once) and revise at document level. With 1M-token context there is no technical reason to truncate prior text to 300 characters.
- The 400-word section size matches the length band where LongEval found near-perfect length-following, which explains why small chunks feel controllable. That finding is from 2024-era models and may be much looser now.
- This question is cheap to settle empirically in our own pipeline: same plan, three conditions (300-char tail, full prior text, single-pass whole draft), blind pairwise judging.

### Gaps
- No controlled study comparing single-pass whole-article drafting against section-by-section writing on 2026 frontier models. No vendor statement on prose quality as a function of output length.
- Vendor output-token limits were not verified against official documentation; the aggregator sources conflict.
- No practitioner report specific to GPT-5.x or 2026 Claude models surfaced.

## 3. Narrative quality: structure, hooks, voice, and LLM vs professional writers

### Takeaway
The strongest evidence concerns style and voice, and it comes from fiction and creative non-fiction: with prompting alone, expert readers strongly prefer human writing and identify model quirks such as cliché density; fine-tuning on an author's work reverses that preference. I found no study that measures narrative devices in feature journalism (ledes, hooks, scene openings, tension); the nearest work is science-journalism agent loops with a simulated reader.

### Cited Findings
- Chakrabarty, Ginsburg, Dhillon, "Readers Prefer Outputs of AI Trained on Copyrighted Books over Expert Human Writers" (preprint, first posted Oct 2025, revised Mar 2026): blind pairwise judgments from 28 MFA-trained readers and 516 general readers. With in-context prompting, MFA readers strongly disfavoured AI text for stylistic fidelity (OR 0.16) and quality (OR 0.13). After fine-tuning on each author's complete works, MFA readers favoured AI (fidelity OR 8.16, quality OR 1.87) and general readers more so (fidelity OR 16.65, quality OR 5.42). Mediation analysis suggests fine-tuning removes detectable AI quirks such as cliché density; fine-tuned output was flagged by AI detectors 3% of the time vs 97% for in-context prompting. Median cost $81 per author. The reader sample changed between versions (v1 reported 159 readers) (search snippet of the abstract). — [arXiv 2510.13939](https://arxiv.org/abs/2510.13939v4)
- Chakrabarty and Dhillon, "Can Good Writing Be Generative?" (CHI 2026, arXiv Jan 2026): 28 MFA writers competed against three LLMs emulating 50 acclaimed authors. Experts preferred human writing in 82.7% of cases under in-context prompting; this reversed to 62% preference for AI after fine-tuning (search snippet). — [arXiv 2601.18353](https://arxiv.org/abs/2601.18353)
- Chakrabarty, Laban, Wu, "Can AI Writing Be Salvaged?" (arXiv Sep 2024, CHI 2025; older): 18 professional writers edited LLM-generated literary fiction and creative non-fiction using a seven-category taxonomy of idiosyncrasies; the LAMP corpus has 1,057 paragraphs and 8,035 fine-grained edits. Writers agreed on which idiosyncrasies were undesirable (clichéd phrasing, lack of detail, awkward constructions are named in a 2026 citing paper). Preference trend: writer-edited over LLM-edited over LLM-generated (search snippet). — [arXiv 2409.14509](https://arxiv.org/abs/2409.14509)
- JRE-L (Jan 2025): three LLMs in a loop for popular-science articles; a journalist writes, a "general reader" model takes notes on what it understood, an editor directs revisions. Evaluated with automatic metrics and human raters on readability, information conveyance, authenticity and interestingness (search snippet). — [JRE-L](https://arxiv.org/html/2501.16865)
- "Hallucination or Creativity" (Feb 2026) proposes StoryScore for AI-generated scientific stories and argues standard hallucination detectors mistake legitimate narrative reformulation for factual error; the authors say the metric is insufficient for judging narrative quality in absolute terms (search snippet). — [arXiv 2602.02290](https://arxiv.org/html/2602.02290)
- Nonaka and Perry (Oct 2025): network analysis of over 1,200 LLM-generated science-fiction stories finds a strong bias toward tightly knit, positive relationships, i.e. a systematic lack of conflict (search snippet; fiction). — [arXiv 2510.18932](https://arxiv.org/abs/2510.18932)
- A secondary source claims frontier labs have noticed EQ-Bench scores are often negatively correlated with good creative writing; leaderboards disagree on which model writes best (search snippets; unverified claim). — [digitalapplied.com](https://www.digitalapplied.com/blog/which-ai-model-writes-best-leaderboards-disagree); [Hemingway-bench](https://surgehq.ai/blog/hemingway-bench-ai-writing-leaderboard)

### Inferences
- The Chakrabarty line gives the clearest causal statement available: prompted output loses to professionals because of recognisable quirks, and removing the quirks (there, by fine-tuning) flips expert preference. For a prompt-only pipeline this means the ceiling is set by how well the edit stage removes quirks, not by the plan.
- Voice consistency is a document-level property. Writing in 400-word chunks with almost no view of earlier prose gives the model little to keep a voice consistent with; a style sample or the full prior text is the obvious remedy, though I found no study testing it for non-fiction.
- The conflict-avoidance bias found in fiction probably has a non-fiction analogue (tidy, positive, balanced conclusions; the Wikipedia guide's "despite these challenges" endings), so tension has to be specified in the plan rather than expected from the writer.
- JRE-L's simulated-reader note-taking is the closest published mechanism for checking whether a popular article actually lands with a lay reader.

### Gaps
- No study found that measures ledes, hooks, scene-based openings, story arcs or tension in LLM-written feature or popular-science articles.
- No evidence on voice consistency across 3,000–10,000 words of non-fiction.
- Fine-tuning results are for emulating specific literary authors in English; transfer to journalistic non-fiction and to Russian is untested.

## 4. "AI-slop": cataloguing the tells and what actually removes them

### Takeaway
The tells are well catalogued and they move: vocabulary lists differ by model generation, and Wikipedia's guide now files em dashes under historical indicators. On removal, the measured methods are decoder-level (antislop sampler, FTPO fine-tuning) and human or LLM editing; prompt-level banlists have no rigorous positive evidence, and one mechanistic study shows that naming a forbidden word can prime it.

### Cited Findings

Catalogues
- Wikipedia's "Signs of AI writing" (as fetched Nov 2026; summarised by a fetch tool, so wording should be checked on the page) is framed as a descriptive field guide, not a ban list: signs point to possible problems, many also occur in human editorials and blogs, and detectors and human judgment are both unreliable. — [Wikipedia: Signs of AI writing](https://en.wikipedia.org/wiki/Wikipedia:Signs_of_AI_writing)
- Content-level signs listed there: inflated significance and legacy ("stands as", "is a testament", "pivotal", "evolving landscape"); superficial analysis in trailing "-ing" phrases ("highlighting", "reflecting", "fostering"); vague attribution ("experts argue"); formulaic "despite these challenges" conclusions. Language-level signs: avoiding plain "is/are" ("serves as", "boasts"), negative parallelism ("not just X, but also Y", "not X, but Y", "Y rather than X"), rule of three. Style signs: title-case headings, overused boldface, inline-header bullet lists, emoji, curly quotes. — [Wikipedia: Signs of AI writing](https://en.wikipedia.org/wiki/Wikipedia:Signs_of_AI_writing)
- The guide dates vocabulary by model era: 2023 to mid-2024 (delve, tapestry, testament, intricate, meticulously, underscore, vibrant…); mid-2024 to mid-2025 (align with, fostering, highlighting, showcasing…); mid-2025 to mid-2026 (emphasizing, enhance, highlighting, showcasing); and a mid-2026-onward list (challenge, clearer, dependable, foster, leverage, matters, practical, prioritize, quietly, steady…) with shorter 8–20-word sentences. "Delve" peaked in 2023–early 2024 and dropped sharply in 2025. — [Wikipedia: Signs of AI writing](https://en.wikipedia.org/wiki/Wikipedia:Signs_of_AI_writing)
- The guide's "historical indicators" (once common, now faded) include promotional language (2023–2025), elegant variation, section summaries, and em dashes (2022 to September 2026). Its "ineffective indicators" include perfect grammar, bland prose, formal prose in general, and transition words alone. — [Wikipedia: Signs of AI writing](https://en.wikipedia.org/wiki/Wikipedia:Signs_of_AI_writing)
- Earlier wording of the guide, quoted in Oct 2025: LLMs use em dashes more often and more formulaically than humans, and the sign is most useful in combination with others (search snippet). — [FlowingData](https://flowingdata.com/2025/10/20/signs-of-ai-writing-on-wikipedia/)
- Pangram, "9 Signs of AI Writing" (page marked updated Nov 2026; vendor data over "millions" of documents, rates per 10,000 words, human vs AI): markdown in plain-text contexts 8 vs 90 (12x); overused AI words and phrases 3 vs 30 (12x); em dashes 2 vs 17 (10x); bullet lists 3 vs 28 (9x); triads 5 vs 19 (4x); "not just X but Y" 1 vs 3 (3x); unusual Unicode 28 vs 71 (3x); AI-style headers and intros 1 vs 2 (2x); emojis 0.1 vs 0.2 (2x). Pangram says these tells are not inputs to its detector and none is conclusive alone. — [Pangram](https://www.pangram.com/signs-of-ai-writing)
- Sources conflict on em dashes: Pangram's November 2026 page still reports a 10x rate, while the Wikipedia guide lists em dashes as a faded indicator after September 2026. Pangram's corpus spans older model output, which may explain the difference. — [Pangram](https://www.pangram.com/signs-of-ai-writing); [Wikipedia: Signs of AI writing](https://en.wikipedia.org/wiki/Wikipedia:Signs_of_AI_writing)

Removal methods with measurements
- Antislop (Paech et al., arXiv Oct 2025, ICLR 2026): some slop patterns appear over 1,000x more often in LLM output than in human text. The Antislop Sampler backtracks to the first token of a banned pattern, lowers its probability and resamples; it suppresses 8,000+ patterns while maintaining quality, whereas plain token banning becomes unusable at 2,000. FTPO fine-tuning achieves 90% slop reduction while maintaining or improving GSM8K, MMLU and creative-writing scores; DPO gives weaker suppression with significant degradation in writing quality and lexical diversity. — [Antislop](https://arxiv.org/abs/2510.15061)
- The sampler cuts throughput by 69–96% at banlist sizes of 1k–8k, and requires logit access, so it applies to open-weight models or backends that expose it (search snippet); a vLLM port exists for OpenAI-compatible APIs. — [Antislop PDF](https://arxiv.org/pdf/2510.15061); [antislop-vllm](https://github.com/sam-paech/antislop-vllm)
- Fine-tuning on target-author text removed detectable quirks and flipped expert preference (see section 3). — [arXiv 2510.13939](https://arxiv.org/abs/2510.13939v4)
- Editing: professional edits of LLM text were preferred over LLM self-edits, which were preferred over unedited output (2024, older). — [arXiv 2409.14509](https://arxiv.org/abs/2409.14509)
- "Can You Make It Sound Like You?" (Apr 2026): participants who post-edited LLM drafts made them sound significantly more like their own writing and significantly less like LLM text (search snippet). — [arXiv 2604.24444](https://arxiv.org/html/2604.24444)

Prompt-level bans
- "Semantic Gravity Wells" (preprint, 12 Jan 2026; one model, Qwen2.5-7B-Instruct; single forbidden words): violation rates of negative constraints rose from about 9% to about 46% as the model's baseline probability of the word rose. Of classified failures, 87.5% were priming failures, where naming the forbidden word activates it. Authors suggest, without testing, category-level constraints, positive reframing, and post-generation filtering. — [arXiv 2601.08070](https://arxiv.org/html/2601.08070v1)
- The Antislop abstract does not test prompt-based banlists at all. — [Antislop](https://arxiv.org/abs/2510.15061)
- Anthropic's prompting guidance specifies the desired style positively (flowing prose in complete paragraphs, minimal markdown) and notes that the prompt's own formatting influences the output's formatting (search snippet). — [Claude prompting best practices](https://platform.claude.com/en/docs/build-with-claude/prompt-engineering/claude-prompting-best-practices)
- Anecdotal only: blog posts report that a bare "no em dashes" instruction fails within a couple of hundred words, that pairing the ban with a replacement ("use commas or periods") works better, and that showing bad examples in the prompt increases the pattern. One source instead says short isolated bans work fine on strong models and the problem is stacked prohibitions (search snippets; uncontrolled). — [Qwil AI](https://qwil.ai/2026/05/11/how-to-stop-chatgpt-from-using-em-dashes/); [Agent Autopsies](https://agentautopsies.substack.com/p/i-pavlovd-my-agent-into-doing-the); [ai-tldr.dev](https://ai-tldr.dev/learn/prompt-engineering/prompting-basics/negative-prompting-constraints-llm/)

Russian
- Russian-language work found is detection-focused, not stylistic: a November 2026 paper shows detection accuracy for Russian shifts from 0.621 to 0.99 depending on how the text was produced; LLMTrace (Sep 2025) is a bilingual English/Russian corpus for localising AI-written spans; RuATD and CoAT are the large Russian detection corpora (search snippets). — [arXiv 2611.05385](https://arxiv.org/pdf/2611.05385); [LLMTrace](https://arxiv.org/html/2509.21269)

### Inferences
- Passing a list of anti-patterns into every writer prompt is the least supported technique in the set. The only mechanistic evidence (small model, single words) says naming the pattern primes it, and practitioner reports say bans without replacements decay. The better-supported placement for an anti-pattern list is after generation: a deterministic detector (regex or frequency counts) plus a targeted rewrite of flagged spans, which is the prompt-only analogue of the antislop sampler's detect-and-resample loop.
- Because the tells shift with each model generation, a static list ages within months and suppressing one set tends to surface substitutes (the guide's mid-2026 list is mostly plain words like "quietly" and "steady"). The list should be derived from our own outputs per model, the way Antislop profiles each model against a human baseline.
- Structural tells (negative parallelism, triads, tidy upbeat endings, trailing "-ing" analysis) are more stable across model generations than vocabulary, so they deserve the detector effort.
- For closed frontier APIs, sampler and FTPO are unavailable; the realistic stack is positive style specification with exemplars, post-hoc detection, and an edit pass.

### Gaps
- No controlled study of prompt banlists on frontier models, and none on whether long anti-pattern lists degrade other aspects of prose.
- No catalogue of Russian-language LLM stylistic tells found; the English lists do not transfer directly (different punctuation norms, different clichés).
- The Wikipedia page was read through a summarising fetch in two of three chunks; the final 50,000 characters were not read, and specific word lists should be re-checked on the page.

## 5. Iterative editing: critic loops, cross-model review, number of cycles

### Takeaway
Review loops help, with gains concentrated in the first two or three rounds in every study I found. The benefit of a different model as reviewer is complementary coverage, not higher accuracy: one 2026 study found a cross-model reviewer no better than the same model in a fresh session, but a mix of the two caught more errors than two same-model reviews.

### Cited Findings
- "When Does a Second Model Help?" (Oct 2026, single author; 30 artifacts, 150 planted errors, 900 review sessions, three reviewer models from two developers): a top-tier cross-model reviewer did not differ significantly in F1 from a same-model review in a fresh session. The two found partly different errors (Jaccard overlap 41.2%). One same-model fresh review plus one cross-model review matched 56.7% of planted errors vs 42.7% for two same-model reviews (Holm-adjusted p = .006). A lightweight cross-model reviewer scored no higher than same-model review. The task is error verification, not prose quality (abstract only). — [arXiv 2610.01471](https://arxiv.org/abs/2610.01471)
- "Pride and Prejudice" (Feb 2024, older): self-refine improves fluency and understandability but amplifies self-bias; larger models and external feedback with accurate assessment reduce it (search snippet). — [arXiv 2402.11436](https://arxiv.org/abs/2402.11436)
- "Do LLM Evaluators Prefer Themselves for a Reason?" (Apr 2025): much self-preference in capable models is legitimate; harmful self-preference persists mainly where the evaluator is weak as a generator on that instance (search snippet). — [arXiv 2504.03846](https://arxiv.org/html/2504.03846v3)
- Round counts: a children's collaborative-storytelling study (2026) found progressively smaller gains per Writer–Editor iteration, with diminishing returns after the second or third loop (analysis capped at five). A SIGDIAL 2025 ideation study found critique–revision improves diversity and quality up to three iterations, with a fourth negligible and sometimes harmful. A market-research report system (Aug 2025) needed at most four rounds, and warned that reviewer scores may rise simply because a revision is expected to be better, so it added pairwise checks. A proposal-review system capped at three iterations and stopped when revisions were near-duplicates (cosine similarity above 0.90) (search snippets; small domain-specific studies). — [Collaborative storytelling](https://arxiv.org/html/2605.29625v1); [SIGDIAL 2025](https://aclanthology.org/2025.sigdial-1.26.pdf); [MaRGen](https://arxiv.org/pdf/2508.01370); [AstroReview](https://arxiv.org/pdf/2512.24754)
- Editing hierarchy from professional-writer data: human expert edits over LLM edits over no edits (2024, older). — [arXiv 2409.14509](https://arxiv.org/abs/2409.14509)
- GEIS (Jul 2026): turning recurring evaluator findings into permanent rule patches for the writing skill raised the average rubric score from 82.90 to 86.95 across 20 topics. — [GEIS](https://arxiv.org/abs/2607.11503)
- JRE-L (Jan 2025): a reader-model whose comprehension notes drive the editor is an alternative to a pure critic (search snippet). — [JRE-L](https://arxiv.org/html/2501.16865)

### Inferences
- Our cross-model review cycle is consistent with current evidence, with two refinements: the reviewer must be a strong model (a light one adds nothing), and one cross-model plus one fresh-context same-model review is better supported than two reviews from the same source.
- Two to three review rounds is the defensible default; beyond that, add a stopping rule (near-duplicate revision) rather than more rounds.
- Judge scores that rise across rounds are not evidence of improvement on their own; blind pairwise comparison of round N against round N−1 is the control the report-writing study used.
- "Review and patch" operates on a finished draft, so it can fix local prose but is poorly placed to fix structural problems (redundancy across sections, missing arc) that originate in the chunked writing step. The draft-centric systems (TTD-DR, GEIS) revise at document level for that reason.

### Gaps
- No controlled study of review-round count for long-form narrative prose specifically.
- No head-to-head of cross-model critique vs self-refine on writing quality (the 2026 study measures planted-error detection).
- No evidence on patch-style edits versus full-section or full-draft rewrites.

## 6. Products and open-source projects for narrative long-form from research (2025–2026)

### Takeaway
I found no product or open-source project in 2025–2026 that specifically targets narrative, feature-style longreads built on deep research. The ecosystem splits into deep-research agents that emit structured cited reports and fiction generators; the narrative non-fiction niche appears unoccupied in what the searches surfaced.

### Cited Findings
- Deep-research repos output structured cited reports, not narrative: dzhng/deep-research (minimal iterative research agent), tarun7r/deep-research-agent (LangGraph multi-agent, citation-backed reports), lukeswade/deep-research (self-hosted) (search snippets). — [dzhng/deep-research](https://github.com/dzhng/deep-research); [tarun7r/deep-research-agent](https://github.com/tarun7r/deep-research-agent); [lukeswade/deep-research](https://github.com/lukeswade/deep-research)
- Agentic-Blog-Generator outlines, researches, drafts section by section and revises, with a style setting that includes "narrative"; it is the nearest fit and is a small personal repo (search snippet). — [Agentic-Blog-Generator](https://github.com/hibaimrn/Agentic-Blog-Generator)
- Fiction generators with plan-and-scene architectures: GOAT-Storytelling-Agent, StoryDaemon (search snippets). — [GOAT-Storytelling-Agent](https://github.com/GOAT-AI-lab/GOAT-Storytelling-Agent); [StoryDaemon](https://github.com/EdwardAThomson/StoryDaemon)
- Research systems adjacent to the niche: JRE-L for popular-science articles (Jan 2025); Data Journalist Agent, turning data into verifiable multimodal stories (2026); NEWSAGENT benchmark for news writing with an LLM judge on journalistic style (Sep 2025) (search snippets). — [JRE-L](https://arxiv.org/html/2501.16865); [Data Journalist Agent](https://arxiv.org/pdf/2606.11176); [NEWSAGENT](https://arxiv.org/pdf/2509.00446)
- TTD-DR has an open-source reimplementation in OptiLLM (search snippet). — [Hugging Face paper page](https://huggingface.co/papers/2507.16075)

### Inferences
- A pipeline aimed at narrative longreads has no direct open-source reference implementation to copy; the useful borrowings are components: outline practice from survey generators, draft-level refinement from TTD-DR, simulated reader from JRE-L, state tracking from fiction systems, slop profiling from Antislop.

### Gaps
- Only one broad search was run for products; commercial tools (and narrative modes of the major vendors' deep-research products) were not investigated, so absence here is weak evidence.
- No quality evaluation exists for any of the listed repos.

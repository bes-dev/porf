# Architectures of state-of-the-art deep research agents (as of November 2026)

Research date: 2026-11-29. Every fact carries the date of its source. Items dated 2024 or earlier are flagged "OLDER". "Vendor-confirmed" = stated in the vendor's own blog/docs/paper; "third-party" = secondary write-up, not verified against a primary source.

## 1. How are the commercial systems designed?

### Takeaway
Every commercial system for which architecture is public is a model-driven tool-calling loop (plan -> search -> read full pages -> iterate -> write with citations), run in the background for minutes, with a reasoning model at the core; none uses simulated persona conversations. They differ in how parallelism is obtained: Anthropic and xAI use lead-agent + parallel subagents, OpenAI ships a single RL-trained browsing model, Google exposes a packaged agent with a plan-approval step, and Perplexity (June 2026) has the model write code that fans out hundreds to thousands of retrievals in a sandbox.

### Cited Findings

**Anthropic — Claude Research (vendor-confirmed engineering post, 13 June 2025)**
- Orchestrator-worker pattern: a lead agent plans, then spawns subagents that search in parallel; each subagent has its own context window, tools, prompt and exploration path, uses interleaved thinking to evaluate tool results, and returns condensed findings to the lead — [Anthropic Engineering](https://www.anthropic.com/engineering/multi-agent-research-system)
- Models at publication: Claude Opus 4 as lead, Claude Sonnet 4 as subagents; this configuration beat single-agent Opus 4 by 90.2% on Anthropic's internal research eval (internal eval, not independently reproduced) — [Anthropic Engineering](https://www.anthropic.com/engineering/multi-agent-research-system)
- The lead saves its plan to external memory because context beyond 200,000 tokens is truncated; near context limits agents summarize completed phases, store essentials externally, and can spawn fresh subagents with clean contexts — [Anthropic Engineering](https://www.anthropic.com/engineering/multi-agent-research-system)
- Separate citation stage: a CitationAgent receives the documents and the finished report and attaches claims to specific sources — [Anthropic Engineering](https://www.anthropic.com/engineering/multi-agent-research-system)
- Effort-scaling rules are embedded in the prompt: simple fact-finding = 1 agent, 3-10 tool calls; direct comparisons = 2-4 subagents with 10-15 calls each; complex research = more than 10 subagents with divided responsibilities. Lead spawns 3-5 subagents at once; subagents call 3+ tools in parallel; parallelization cut research time by up to 90% on complex queries — [Anthropic Engineering](https://www.anthropic.com/engineering/multi-agent-research-system)
- Token budget: agents use about 4x the tokens of chat, multi-agent systems about 15x. On BrowseComp, token usage alone explained 80% of performance variance; adding tool-call count and model choice brings it to 95% — [Anthropic Engineering](https://www.anthropic.com/engineering/multi-agent-research-system)
- Execution was synchronous at publication: the lead waits for each batch of subagents to finish (a stated bottleneck); asynchronous execution was listed as future work — [Anthropic Engineering](https://www.anthropic.com/engineering/multi-agent-research-system)
- Subagents can write outputs to external storage (filesystem artifacts) and pass lightweight references back, to avoid a "game of telephone" through the lead — [Anthropic Engineering](https://www.anthropic.com/engineering/multi-agent-research-system)
- Search guidance in prompts: start with short, broad queries, then narrow; use extended thinking as a planning scratchpad — [Anthropic Engineering](https://www.anthropic.com/engineering/multi-agent-research-system)
- May 2025: an expanded research mode was reported to crawl "hundreds" of internal and external sources, in beta for Max, Team, Enterprise (third-party news report) — [TechCrunch](https://techcrunch.com/2025/05/01/anthropic-lets-you-connect-apps-to-claude/)
- 2026 (search-result summary of Anthropic's blog, February 2026): "dynamic filtering" for the API web search / web fetch tools — Claude writes and runs code that filters search results before they enter the context window; Anthropic reported an average 11% improvement on BrowseComp and DeepSearchQA with 24% fewer input tokens; on by default with Sonnet 4.6 / Opus 4.6 and tool version `web_search_20260209`+ — [Claude blog](https://claude.com/blog/improved-web-search-with-dynamic-filtering)

**OpenAI — ChatGPT deep research and API (vendor-confirmed)**
- Launch 2 Feb 2025: powered by a version of o3 "optimized for web browsing and data analysis", trained with end-to-end reinforcement learning on browsing and reasoning tasks; tools are web browsing (plus user files) and Python; runs take about 5-30 minutes; cites specific sentences/passages — [OpenAI](https://openai.com/index/introducing-deep-research/)
- Launch benchmarks (Feb 2025): 26.6% on Humanity's Last Exam (vs 9.1% for o1); GAIA average 72.57 (cons@64) vs prior best 63.64 — [OpenAI](https://openai.com/index/introducing-deep-research/)
- Vendor-stated limitations (Feb 2025): can hallucinate or make wrong inferences, struggles to separate authoritative information from rumors, weak confidence calibration — [OpenAI](https://openai.com/index/introducing-deep-research/)
- Timeline on the same page: 24 Apr 2025 lightweight version on o4-mini; 17 Jul 2025 visual-browser access via ChatGPT agent ("agent mode"); 10 Feb 2026 connect to any MCP server or app, restrict searches to trusted sites, real-time progress, mid-task interruption with follow-up prompts or new sources — [OpenAI](https://openai.com/index/introducing-deep-research/)
- 10 Feb 2026 update moved deep research to GPT-5.2 and added an editable research plan (third-party news coverage of the OpenAI update) — [Neowin](https://www.neowin.net/amp/openai-upgrades-chatgpt-deep-research-with-gpt-52-and-real-time-controls/); [TechNews](https://technews.tw/2026/02/11/updates-to-deep-research-in-chatgpt/)
- API (search-result summary of OpenAI docs/cookbook): deep research runs through the Responses API with `o3-deep-research` / `o4-mini-deep-research`, tools = web search, remote MCP servers, file search over vector stores, optional code interpreter; background mode + webhooks recommended; the API does not include the clarification or prompt-rewriting step that ChatGPT has, so developers add it themselves; `max_tool_calls` caps total tool calls and is the main cost/latency lever; the model "autonomously plans sub-questions, uses tools like web search and code execution" and exposes intermediate reasoning summaries and search calls — [OpenAI Cookbook](https://developers.openai.com/cookbook/examples/deep_research_api/introduction_to_deep_research_api); [OpenAI docs](https://developers.openai.com/api/docs/guides/deep-research)
- The docs page as fetched on 2026-11-29 describes the current web search tool for research: recommend a reasoning model at `high`/`xhigh` effort; `web_search` tool actions are `search`, `open_page`, `find_in_page`; controls include domain `filters` (up to 100 domains), `search_context_size`, a `sources` field listing every URL consulted (more than the cited ones); output carries `url_citation` annotations with start/end indices; `o4-mini` in Responses shut down 23 Oct 2026 — [OpenAI docs](https://developers.openai.com/api/docs/guides/deep-research.md)

**Google — Gemini Deep Research (vendor-confirmed docs/blog)**
- Deep Research agent launched for developers on 11 Dec 2025 via the Interactions API (single `/interactions` endpoint; you pass an agent name instead of a model name), alongside the DeepSearchQA benchmark — [Google blog](https://blog.google/technology/developers/deep-research-agent-gemini-api/); [Google blog — Interactions API](https://blog.google/technology/developers/interactions-api)
- Current agents (docs fetched 2026-11-29): `deep-research-preview-04-2026` (speed, streaming to a UI) and `deep-research-max-preview-04-2026` (maximum comprehensiveness); both still in preview; the underlying Gemini model is not named — [Google AI docs](https://aistudio.google.com/docs/deep-research.md.txt)
- Loop is described as Plan -> Search -> Read -> Iterate -> Output. Default tools: Google Search, URL Context (page reading), Code Execution; optional remote MCP servers and File Search over private stores — [Google AI docs](https://aistudio.google.com/docs/deep-research.md.txt)
- `collaborative_planning=true` returns a proposed plan instead of a report; the plan is refined across calls with `previous_interaction_id` and then approved — [Google AI docs](https://aistudio.google.com/docs/deep-research.md.txt)
- Must run with `background=true`; "several minutes"; `thinking_summaries="auto"` exposes intermediate reasoning; `visualization="auto"` lets the agent produce charts as images — [Google AI docs](https://aistudio.google.com/docs/deep-research.md.txt)

**Perplexity (vendor-confirmed blog, 11 June 2026; earlier launch Feb 2025)**
- Feb 2025 launch: iteratively searches, reads documents, reasons about next steps and refines its plan (third-party report of vendor description) — [TechCrunch](https://techcrunch.com/2025/02/15/perplexity-launches-its-own-freemium-deep-research-product/)
- 11 June 2026, "Deep Research in Computer": built on "Search as Code" — the model writes code that designs and executes retrieval; the code runs in a sandbox next to the model; a single run can issue hundreds or thousands of targeted retrievals in parallel, follow new threads and retry; results are deduplicated, joined and filtered in code before the model sees them; the model tracks which sources were pulled and how they scored and can change course mid-search — [Perplexity blog](https://www.perplexity.ai/hub/blog/deep-research-now-in-computer)
- Subtasks are routed across "20+ frontier models" (unnamed); retrieval spans live web, internal sources via Connectors, and premium sources (Statista, PitchBook, CB Insights); every factual claim gets an inline numbered citation; vendor claims gains on HLE, BrowseComp, DeepSearchQA without giving numbers in text — [Perplexity blog](https://www.perplexity.ai/hub/blog/deep-research-now-in-computer)

**xAI — Grok**
- Vendor docs (2026): `grok-4.20-multi-agent` model, "Realtime Multi-agent Research": several agents work in parallel, each contributing findings; a designated leader agent synthesizes the final answer; agent count configurable at 4 (focused) or 16 (comprehensive); docs warn of significantly higher token and tool-call usage — [xAI docs](https://docs.x.ai/developers/model-capabilities/text/multi-agent)
- Third-party (2026): the multi-agent model is an inference-time architecture rather than a developer framework, priced around $10/$50 per million tokens, roughly 5x standard Grok 4.20 (unverified) — [dev.to](https://dev.to/jangwook_kim_e31e7291ad98/grok-4-multi-agent-architecture-dev-guide-2026-2poc)

**Cross-vendor summary in the literature**
- A March 2026 survey describes the "common design" as: short interactive intent confirmation -> MasterAgent plans and saves the plan to memory -> SubAgents each research one task with interleaved thinking -> ReviewAgent checks that every claim is attributed -> cited output; it states this was inspired by Anthropic's Claude Research agent, and that reliable harnesses "sometimes matter more than the LLMs" — [arXiv 2603.28361](https://arxiv.org/html/2603.28361)
- The same survey lists other closed entrants (Kimi, Doubao, MiniMax, Ernie, StepFun) and open ones (Qwen, DeepSeek, GLM, MiroThinker, SciMaster, DeerFlow) — [arXiv 2603.28361](https://arxiv.org/html/2603.28361)

### Inferences
- The shared skeleton across vendors is: (optional) clarify/plan approval -> autonomous loop with search + full-page fetch + code execution -> final write -> citation attachment. The clarification/plan step lives in the product layer, not in the research model (OpenAI states this explicitly for its API; Google exposes it as a flag).
- Stopping is model-decided within a hard budget (OpenAI `max_tool_calls`, Anthropic prompt-level effort rules, time-boxed background runs) rather than a fixed number of rounds.
- By 2026 the frontier moved from "tool call per search" to "code that orchestrates many searches" (Perplexity Search as Code, Anthropic dynamic filtering): retrieval fan-out and filtering happen outside the context window.

### Gaps
- OpenAI has not published the internal orchestration of ChatGPT deep research (whether it uses subagents); only the model, tools and training method are confirmed. Which model powers it after Feb 2026 (GPT-5.2) was not found.
- The fetched OpenAI docs page mentioned a model name `gpt-6.2-astra` as the recommended reasoning model; I could not corroborate this name elsewhere, so it is not used as a finding.
- Google does not disclose the Gemini model, the internal agent topology, search counts or cost for Deep Research / Deep Research Max.
- No official xAI description of DeepSearch/DeeperSearch internals was found; only the multi-agent API model is documented.
- No official 2026 Anthropic post updating the June 2025 architecture (e.g. async subagents, newer models in Research) was found; third-party claims about 2026 Research changes were not verified.
- Perplexity's numeric benchmark scores are only in charts that could not be read.

## 2. What do the main open-source systems look like now?

### Takeaway
Open-source converged on the same design as the vendors: LangChain's Open Deep Research and DeerFlow both abandoned their fixed plan-and-write graphs for supervisor + isolated sub-agent tool loops (DeerFlow 2.0 is a full rewrite into a general agent harness with sandbox and filesystem), while the research frontier is RL-trained single-agent ReAct models (Tongyi DeepResearch, MiroThinker) with periodic context reconstruction. STORM/Co-STORM shows no release news since January 2025 and has no named successor.

### Cited Findings

**LangChain open_deep_research (post dated 16 July 2025)**
- Three phases on LangGraph: (1) Scope — clarifying questions, then the chat is condensed into a research brief; (2) Research — a supervisor splits the brief into independent sub-topics and delegates to sub-agents, each a tool-calling loop over search/MCP tools ending with an LLM call that writes a cited answer; the supervisor reviews results and can spawn more sub-agents for gaps; (3) Write — one single-shot LLM call over the brief and all findings — [LangChain blog](https://www.langchain.com/blog/open-deep-research)
- Context handling: each sub-agent has an isolated context window; sub-agents clean findings before returning (dropping failed calls, irrelevant pages, raw scraped text); the brief replaces full chat history — [LangChain blog](https://www.langchain.com/blog/open-deep-research)
- Evolution: an earlier version wrote report sections in parallel with research; sections came out disjoint, so writing moved to one pass after all research — [LangChain blog](https://www.langchain.com/blog/open-deep-research)
- The earlier design is characterized by the TTD-DR authors (July 2025) as: outline the report structure, then research each section separately — [arXiv 2507.16075](https://arxiv.org/html/2507.16075v1)
- The supervisor chooses depth: simple requests may finish without spawning sub-agents — [LangChain blog](https://www.langchain.com/blog/open-deep-research)
- In the DeepResearch Bench paper (ICLR 2026), LangChain Open Deep Research surpassed several proprietary agents, while most fully open-source systems showed significant gaps (search-result summary) — [ICLR 2026 proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/file/465f22be10e07b301c6ed58f0472f704-Paper-Conference.pdf)

**DeerFlow (ByteDance)**
- DeerFlow 2.0 is a ground-up rewrite sharing no code with v1; the original Deep Research framework lives on the `1.x` branch. It positions itself as a "super agent harness" orchestrating sub-agents, memory and sandboxes, extended through skills; built on LangGraph and LangChain; reached #1 on GitHub Trending on 28 Feb 2026 after the v2 launch — [GitHub bytedance/deer-flow](https://github.com/bytedance/deer-flow)
- Harness features listed: plan and spawn sub-agents with tool restrictions, filesystem and sandbox-aware execution (workspace file tools, isolated shell), context compaction, todo counters, task notes, long-term memory, MCP servers; recommended models have 100k+ context, reasoning, multimodal input and strong tool use — [GitHub bytedance/deer-flow](https://github.com/bytedance/deer-flow)
- Sandbox is configurable (local, Docker, Kubernetes pods); a lead agent combines results from parallel isolated sub-tasks (third-party summaries) — [VentureBeat](https://venturebeat.com/orchestration/what-is-deerflow-and-what-should-enterprises-know-about-this-new-local-ai)

**GPT Researcher (README fetched 2026-11-29)**
- Largely a fixed pipeline: a planner generates research questions, execution agents gather information per question, a publisher aggregates; each resource is summarized with source tracking — [GitHub assafelovic/gpt-researcher](https://github.com/assafelovic/gpt-researcher)
- "Deep research" mode is a tree-like recursive exploration with configurable depth and breadth and concurrent branches; about 7-12 minutes and about $1.30 per run; standard report about $0.08 and one minute — [GitHub assafelovic/gpt-researcher](https://github.com/assafelovic/gpt-researcher)
- Pages are scraped (JavaScript-enabled; "dozens of pages" per run); passages are relevance-scored before reaching the LLM (hosted ranker, BM25 fallback, embeddings optional); MCP retrievers supported; multi-agent mode built on LangGraph and AG2 — [GitHub assafelovic/gpt-researcher](https://github.com/assafelovic/gpt-researcher)
- In TTD-DR's July 2025 comparison GPT-Researcher had an 18.3% / 9.4% win rate vs OpenAI Deep Research on LongForm / DeepConsult and 37.7 on GAIA — [arXiv 2507.16075](https://arxiv.org/html/2507.16075v1)

**Stanford STORM / Co-STORM (OLDER: 2024 design)**
- STORM: pre-writing stage (perspective discovery from similar articles, simulated writer-expert conversations grounded in search, outline) then writing stage from outline + references. Co-STORM adds a discourse protocol (LLM experts, moderator, human user) and a dynamic hierarchical mind map. Built on dspy — [GitHub stanford-oval/storm](https://github.com/stanford-oval/storm)
- Latest version mentioned in the README is knowledge-storm v1.1.0 with the most recent news item dated January 2025; no successor project is named; 67 open issues and 58 open PRs at fetch time — [GitHub stanford-oval/storm](https://github.com/stanford-oval/storm)

**Tongyi DeepResearch (Alibaba; WebDancer/WebSailor/WebShaper lineage) — tech report v1 28 Oct 2025, v3 18 May 2026**
- Open-weight agentic model, 30.5B parameters with about 3.3B active per token — [arXiv 2510.24701](https://arxiv.org/abs/2510.24701)
- Default inference is vanilla ReAct (thought-action-observation), chosen deliberately for simplicity with reference to the "Bitter Lesson". Tools: Search, Visit (page reading), Python Interpreter, Google Scholar, File Parser — [arXiv 2510.24701v3](https://arxiv.org/html/2510.24701v3)
- Context management: instead of the full history the agent works from a reconstructed workspace — the question, an evolving compressed report, and the latest action/observation (Markovian state). "Heavy mode" = several such agents research in parallel, each yields a compressed report, a synthesis model merges them — [arXiv 2510.24701v3](https://arxiv.org/html/2510.24701v3)
- Training: agentic continual pre-training (context extended 32K -> 128K), supervised fine-tuning on curated trajectories, then on-policy RL (modified GRPO, binary correctness reward) in a simulated offline Wikipedia environment plus real tools; fully synthetic data pipeline — [arXiv 2510.24701v3](https://arxiv.org/html/2510.24701v3)
- Scores: HLE 32.9, BrowseComp 43.4, BrowseComp-ZH 46.7, GAIA 70.9, xbench-DeepSearch 75.0, WebWalkerQA 72.2, FRAMES 90.6; Heavy mode HLE 38.3, BrowseComp 58.3 — [arXiv 2510.24701v3](https://arxiv.org/html/2510.24701v3)
- Related: WebResearcher / IterResearch (Sept and Nov 2025) formalize deep research as a Markov Decision Process with periodic consolidation into an evolving report ("interaction scaling") — [arXiv 2509.13309](https://arxiv.org/html/2509.13309v2); [arXiv 2511.07327](https://arxiv.org/html/2511.07327v2)

**MiroThinker (MiroMind) — v1.0 Nov 2025, v1.7 March 2026**
- Open-source research agent models scaling "model, context, and interactive" dimensions; v1.0 supports 256K context and up to 600 tool calls per task; authors report performance improves predictably with deeper and more frequent agent-environment interaction — [arXiv 2511.11793](https://arxiv.org/abs/2511.11793); [GitHub MiroMindAI/MiroThinker](https://github.com/MiroMindAI/MiroThinker)
- MiroThinker-1.7 (March 2026) targets stronger step-level reasoning for more effective interaction scaling — [arXiv 2603.15726](https://arxiv.org/pdf/2603.15726)

**WebThinker (Renmin Univ.; arXiv 30 Apr 2025, NeurIPS 2025)**
- A reasoning model interleaves thinking, searching and drafting ("Autonomous Think-Search-and-Draft"); a Deep Web Explorer sub-module searches, navigates links and extracts information when the model hits a knowledge gap; trained with iterative online DPO for tool use — [arXiv 2504.21776](https://arxiv.org/abs/2504.21776)

**Jina node-DeepResearch (README fetched 2026-11-29)**
- Single loop Search -> Read -> Reason until an answer is found or the token budget is exceeded. Each step picks one action: search, visit, reflect, answer. Reflect generates deduplicated sub-questions into a gaps queue; an evaluator checks that the answer is definitive and has references; failed answers are stored and context reset; on budget exhaustion a forced "Beast Mode" final answer — [GitHub jina-ai/node-DeepResearch](https://github.com/jina-ai/node-DeepResearch)
- Actions that produced nothing new are disabled for the next step (no new URLs -> search disabled, etc.). Explicitly does not optimize for long-form reports — [GitHub jina-ai/node-DeepResearch](https://github.com/jina-ai/node-DeepResearch)

**HuggingFace smolagents Open Deep Research (4 Feb 2025)**
- A CodeAgent (actions written as code, not JSON) with a text-based web browser and a text file inspector adapted from Microsoft Magentic-One. GAIA validation 55.15% vs about 33% for the same setup with JSON actions, 67.36% for OpenAI Deep Research, about 46% for Magentic-One — [HuggingFace blog](https://huggingface.co/blog/open-deep-research)
- Rationale: code expresses multi-step and parallel actions in one step (about 30% fewer steps per a cited paper) and holds state in variables — [HuggingFace blog](https://huggingface.co/blog/open-deep-research)

**TTD-DR (Google, 21 July 2025)**
- Structured workflow on Google ADK with Gemini 2.5 Pro: plan -> loop of search-question generation and RAG-style answer retrieval (up to 20 steps) -> final report. Two additions: "denoising with retrieval" (a draft written from internal knowledge first, then revised after every retrieval and used to generate the next query) and "self-evolution" (multiple variants of each component are judged, critiqued, revised and merged) — [arXiv 2507.16075](https://arxiv.org/html/2507.16075v1)
- Results: 69.1% / 74.5% win rate vs OpenAI Deep Research on LongForm Research / DeepConsult; HLE-Search 33.9, GAIA 69.1 (OpenAI DR: 29.1, 67.4). Ablation: backbone agent 39.4 / 24.5; + self-evolution 60.9 / 59.8; + denoising 69.1 / 74.5 — [arXiv 2507.16075](https://arxiv.org/html/2507.16075v1)
- Design rationale: avoids per-section search in order to preserve global context of the report — [arXiv 2507.16075](https://arxiv.org/html/2507.16075v1)

**2026 open-source entries on the DeepResearch Bench leaderboard (search-result summary; scores not verified on the leaderboard itself)**
- MS-Agent Agentic Insight v2 (Qwen3.5-Plus + GPT 5.2) 55.31 (9 Apr 2026); TrajectoryKit 54.92; Deep Dog 1 53.52 (16 Apr 2026); proprietary 1688AILab-DeepResearch at 55.39 was #3 — [GitHub Ayanami0730/deep_research_bench](https://github.com/Ayanami0730/deep_research_bench/tree/Gemini-2.5)

### Inferences
- Fixed vs model-driven today: fixed pipeline = STORM/Co-STORM, GPT Researcher (default and tree mode), TTD-DR (structured but with a draft-in-the-loop); model-driven loop = LangChain ODR (2025+), DeerFlow 2.0, Tongyi DeepResearch, MiroThinker, WebThinker, Jina, smolagents.
- Page reading: all loop-style systems have a dedicated visit/fetch/browser tool returning page content; snippet-only drafting is confined to the 2024-era designs. Raw page text is never carried forward — it is summarized against the sub-question (ODR sub-agent cleanup, Tongyi Visit + evolving report, GPT Researcher passage ranking).
- Three context strategies coexist: (a) sub-agent isolation + compressed return (ODR, DeerFlow, Anthropic); (b) Markovian workspace reconstruction with an evolving report (Tongyi/IterResearch); (c) filesystem offloading (DeerFlow 2.0, Anthropic artifacts).
- The "evolving report / draft as state" idea appears independently in TTD-DR, IterResearch and WebThinker — the report is written incrementally during research and used to steer the next query, rather than being produced only at the end.

### Gaps
- STORM README does not state whether retrieval uses snippets or full pages, and the last commit date could not be read; maintenance status after January 2025 is unconfirmed.
- DeerFlow v1's graph (coordinator/planner/researcher/coder/reporter) is not described in the current README; the exact 2.0 release date and details of its context compaction are in linked guides that were not read.
- GPT Researcher's latest version/date and whether it adopted an agentic loop in 2026 were not determined.
- WebDancer / WebSailor / WebShaper individual papers were not read; only the consolidated Tongyi report was.
- FS-Researcher (filesystem workspace) is referenced in the March 2026 survey but no primary source was retrieved.
- LangChain's later "deepagents" evolution of ODR was not researched from a primary source.

## 3. Is there a consensus shift from fixed pipelines and persona conversations to tool-calling loops with orchestrator + subagents?

### Takeaway
Yes for the loop, partially for subagents: by 2025-2026 vendors, the leading open-source frameworks and surveys all treat a model-driven search-read-reason loop as the default and persona-based simulated conversation has no presence among current top systems; but whether to add subagents is contested (Cognition, equal-budget studies), and the strongest published structured result (TTD-DR) shows that a disciplined workflow with a draft-in-the-loop can beat an agentic commercial product.

### Cited Findings
- Both major open-source frameworks that started as fixed graphs rewrote to agent loops: LangChain ODR (July 2025) moved from parallel per-section writing to supervisor + sub-agents + single-shot write; DeerFlow 2.0 (Feb 2026) is a rewrite sharing no code with v1 — [LangChain blog](https://www.langchain.com/blog/open-deep-research); [GitHub bytedance/deer-flow](https://github.com/bytedance/deer-flow)
- Survey taxonomy (June 2025, rev. Sept 2025) separates static from dynamic workflows and single- from multi-agent composition, and lists "sequential execution inefficiencies" among key limitations — [arXiv 2506.18096](https://arxiv.org/abs/2506.18096)
- A survey titled "Beyond Pipelines: A Survey of the Paradigm Shift toward Model-Native Agentic AI" (Oct 2025) frames the shift explicitly (title only; content not read) — [arXiv 2510.16720](https://arxiv.org/pdf/2510.16720)
- March 2026 survey: the common design is MasterAgent + SubAgents + ReviewAgent — [arXiv 2603.28361](https://arxiv.org/html/2603.28361)
- Tongyi's report argues for plain ReAct over engineered frameworks, citing the Bitter Lesson — [arXiv 2510.24701v3](https://arxiv.org/html/2510.24701v3)
- Evidence for multi-agent: Anthropic's +90.2% over single-agent on an internal eval (June 2025); Tongyi Heavy mode (parallel agents + synthesis) lifts BrowseComp from 43.4 to 58.3 — [Anthropic Engineering](https://www.anthropic.com/engineering/multi-agent-research-system); [arXiv 2510.24701v3](https://arxiv.org/html/2510.24701v3)
- Dissent 1 — Cognition, "Don't Build Multi-Agents" (12 June 2025): subagents make conflicting implicit decisions without shared context; recommends a single-threaded linear agent sharing full traces, plus a dedicated history-compression model for long tasks — [Cognition](https://cognition.com/blog/dont-build-multi-agents)
- Dissent 2 — "At Equal Inference Cost, Multi-Agent Structure Does Not Beat a Single Frozen Agent" (Sept 2026): controlled iso-call comparison with a frozen 7B model on general agent tasks, not deep research specifically (search-result summary) — [arXiv 2609.04217](https://arxiv.org/pdf/2609.04217)
- Dissent 3 — structured pipeline winning: TTD-DR (July 2025), a predefined plan/loop/report workflow, beat OpenAI Deep Research 69.1% / 74.5% in side-by-side long-form comparisons; most of the gain came from self-evolution and draft denoising, not from the backbone workflow (39.4 / 24.5 alone) — [arXiv 2507.16075](https://arxiv.org/html/2507.16075v1)
- Reconciling position — LangChain: use multiple agents only for isolating easily parallelizable sub-topics; keep writing in a single pass because parallel-written sections came out disjoint — [LangChain blog](https://www.langchain.com/blog/open-deep-research)
- Anthropic's own caveat: multi-agent fits tasks with heavy parallelization and information exceeding one context window and costs about 15x chat tokens — [Anthropic Engineering](https://www.anthropic.com/engineering/multi-agent-research-system)
- "An Empirical Study of Multi-Agent Collaboration for Automated Research" (March 2026): under fixed budgets the single-agent baseline improves moderately then plateaus quickly (search-result snippet; multi-agent results not read) — [arXiv 2603.29632](https://arxiv.org/html/2603.29632)

### Inferences
- The consensus is about read-side parallelism and write-side unity: subagents gather and compress independently; one model with the whole picture writes. This is the point where Anthropic, LangChain and Cognition actually agree.
- For a Co-STORM-style system the roundtable of personas has no counterpart in current designs; its function (diverse sub-questions) is served by the lead agent's decomposition and reflection steps. The mind-map/outline survives only as an evolving draft or brief used to steer the search (TTD-DR, IterResearch), not as a container that sections are generated into independently.
- Structure still pays when it is spent on quality control (multiple candidates, judge, revise, draft-conditioned queries) rather than on prescribing the order of research steps.

### Gaps
- No 2025-2026 head-to-head of STORM/Co-STORM against modern agentic systems on a shared benchmark was found in this pass (the DeepResearch Bench paper may include one; not verified).
- The multi-agent benefit is supported mainly by vendor-internal or QA-style evals (BrowseComp); no equal-token-budget comparison on long-form report quality was found.
- Whether Cognition revised its position later was not established from the page read.

## 4. What role do reasoning models, large context windows, native search/fetch tools, and trained-for-research models play?

### Takeaway
The model now does the work that pipeline code used to do: reasoning models plan and evaluate between tool calls, RL-trained browsing models (OpenAI o3-based, Tongyi, MiroThinker) internalize the search loop, and provider-native search/fetch/code-execution tools have largely replaced hand-built retrieval stacks. Large context helps but is not relied upon — every system still compresses.

### Cited Findings
- OpenAI deep research was trained with end-to-end RL on browsing and reasoning tasks (Feb 2025) and moved to GPT-5.2 in Feb 2026 — [OpenAI](https://openai.com/index/introducing-deep-research/); [Neowin](https://www.neowin.net/amp/openai-upgrades-chatgpt-deep-research-with-gpt-52-and-real-time-controls/)
- OpenAI docs recommend a reasoning model at high/xhigh effort for multi-step research and state that reasoning models refine searches as they read results; web search on gpt-5 requires reasoning effort above `minimal` — [OpenAI docs](https://developers.openai.com/api/docs/guides/deep-research.md)
- Anthropic: extended thinking as a planning scratchpad for the lead; interleaved thinking after tool results in subagents; model choice and tokens together explain 95% of BrowseComp variance — [Anthropic Engineering](https://www.anthropic.com/engineering/multi-agent-research-system)
- Native tools: OpenAI `web_search` with `search` / `open_page` / `find_in_page`; Gemini agent with Google Search + URL Context + Code Execution by default; Anthropic web search + web fetch with automatic code-execution-based filtering — [OpenAI docs](https://developers.openai.com/api/docs/guides/deep-research.md); [Google AI docs](https://aistudio.google.com/docs/deep-research.md.txt); [Claude blog](https://claude.com/blog/improved-web-search-with-dynamic-filtering)
- Code as the action space: smolagents code actions 55.15% vs about 33% with JSON on GAIA (Feb 2025); Perplexity Search as Code (June 2026); Anthropic dynamic filtering +11% accuracy with 24% fewer input tokens (2026) — [HuggingFace blog](https://huggingface.co/blog/open-deep-research); [Perplexity blog](https://www.perplexity.ai/hub/blog/deep-research-now-in-computer); [Claude blog](https://claude.com/blog/improved-web-search-with-dynamic-filtering)
- Trained research models: Tongyi DeepResearch reaches GAIA 70.9 and BrowseComp 43.4 with a 30.5B (3.3B active) open model via agentic pre-training + SFT + on-policy RL; its authors state the 128K context is insufficient for the hardest long-horizon tasks — [arXiv 2510.24701v3](https://arxiv.org/html/2510.24701v3)
- MiroThinker: 256K context and up to 600 tool calls; performance scales with interaction depth — [GitHub MiroMindAI/MiroThinker](https://github.com/MiroMindAI/MiroThinker)
- Context limits still bind: Anthropic's lead persists its plan because context past 200K tokens is truncated (June 2025) — [Anthropic Engineering](https://www.anthropic.com/engineering/multi-agent-research-system)
- Model strength vs scaffold: in TTD-DR's ablation Gemini 2.5 Pro + plain search reaches 35.0 / 19.6 win rate vs OpenAI DR; the full scaffold reaches 69.1 / 74.5 with the same model — [arXiv 2507.16075](https://arxiv.org/html/2507.16075v1)
- Agentic RL (GRPO variants, rubric-based rewards) is identified as a major research focus; open-weight agents trail closed ones but the gap is "not significant" (March 2026) — [arXiv 2603.28361](https://arxiv.org/html/2603.28361)
- Multi-model routing: Perplexity routes subtasks across 20+ models; Anthropic pairs a stronger lead with cheaper subagents — [Perplexity blog](https://www.perplexity.ai/hub/blog/deep-research-now-in-computer); [Anthropic Engineering](https://www.anthropic.com/engineering/multi-agent-research-system)

### Inferences
- Two routes to SOTA coexist: strong general reasoning model + harness (Anthropic, Google, LangChain, DeerFlow) versus a smaller specialized RL-trained agent with a minimal ReAct scaffold (Tongyi, MiroThinker). OpenAI's product combined both.
- Scaffold still matters on long-form report quality (TTD-DR ablation), less so on short-answer browsing benchmarks, where tokens and model dominate.
- Larger windows raise the ceiling per agent but the design answer to context remains compression/isolation, since tool output grows faster than windows.

### Gaps
- No controlled study was found isolating the effect of 1M-token context windows on deep research quality.
- Which underlying models power Gemini Deep Research (Apr 2026 versions) and Claude Research in late 2026 is not public in the sources read.

## 5. Known failure modes and engineering lessons

### Takeaway
The recurring problems are context blow-up from raw tool output, poorly scoped subagents (duplicate or runaway work), incoherent reports when writing is parallelized, low-quality sources, and cost that scales with tokens; the recurring fixes are compressing at every hand-off, explicit task briefs, effort budgets in the prompt, single-pass writing, and a separate citation/verification pass.

### Cited Findings
- Early failure modes at Anthropic (June 2025): spawning 50 subagents for simple queries; endless searching for nonexistent sources; excessive inter-agent status updates; overly long and specific search queries; subagents duplicating each other's searches. Fix: each subagent gets an explicit objective, output format, tool guidance and task boundaries — [Anthropic Engineering](https://www.anthropic.com/engineering/multi-agent-research-system)
- Source quality: human testing found a bias toward SEO content farms over authoritative sources; fixed with source-quality heuristics in prompts — [Anthropic Engineering](https://www.anthropic.com/engineering/multi-agent-research-system)
- OpenAI (Feb 2025): difficulty separating authoritative information from rumors; poor uncertainty calibration; hallucinated facts — [OpenAI](https://openai.com/index/introducing-deep-research/)
- Tool ergonomics: letting Claude rewrite tool descriptions after diagnosing failures cut task completion time by 40% — [Anthropic Engineering](https://www.anthropic.com/engineering/multi-agent-research-system)
- Cost: about 15x chat tokens for multi-agent; xAI warns its 4/16-agent model uses significantly more tokens and tool calls; OpenAI exposes `max_tool_calls` as the cost lever — [Anthropic Engineering](https://www.anthropic.com/engineering/multi-agent-research-system); [xAI docs](https://docs.x.ai/developers/model-capabilities/text/multi-agent); [OpenAI docs](https://developers.openai.com/api/docs/guides/deep-research)
- Coordination: parallel-written sections are disjoint -> write once at the end (LangChain, July 2025); subagents make conflicting implicit decisions without shared context (Cognition, June 2025) — [LangChain blog](https://www.langchain.com/blog/open-deep-research); [Cognition](https://cognition.com/blog/dont-build-multi-agents)
- Context: a single agent comparing several subjects juggles unrelated tool output and researches each less deeply -> isolate per sub-topic and return cleaned findings — [LangChain blog](https://www.langchain.com/blog/open-deep-research)
- Per-section search loses global context of the report (TTD-DR rationale) — [arXiv 2507.16075](https://arxiv.org/html/2507.16075v1)
- Production engineering: stateful long runs need durable execution, checkpoints, resume-from-failure and retries; rainbow deployments so running agents are not broken by updates; tracing of decision patterns; synchronous subagent batches are a bottleneck — [Anthropic Engineering](https://www.anthropic.com/engineering/multi-agent-research-system)
- Loop hygiene (Jina): disable an action for the next step when it yielded nothing new; deduplicate sub-questions; store failed answers; force a final answer on budget exhaustion — [GitHub jina-ai/node-DeepResearch](https://github.com/jina-ai/node-DeepResearch)
- Evaluation practice: start with about 20 real queries; LLM judge with a rubric (factual accuracy, citation accuracy, completeness, source quality, tool efficiency) plus human review — [Anthropic Engineering](https://www.anthropic.com/engineering/multi-agent-research-system)
- Quality ceiling: on DeepResearch Bench II (Jan 2026; 132 tasks, 9,430 binary rubrics over information recall, analysis, presentation) even the strongest agents satisfy fewer than 50% of rubrics — [arXiv 2601.08536](https://arxiv.org/abs/2601.08536)
- Multi-agent setups can amplify errors if several agents independently find the same wrong information (commentary) — [IBM Think](https://ibm.com/think/news/after-deep-research)
- Evaluation metrics are misaligned with practical objectives of deep research agents (survey, 2025) — [arXiv 2506.18096](https://arxiv.org/abs/2506.18096)

### Inferences
- For a pipeline that drafts from search snippets, the highest-leverage gaps relative to current practice are: no full-page reading, no per-source compression against the sub-question, no model-controlled stopping/effort budget, and no dedicated citation verification pass.
- The lessons are consistent across independent teams, which makes them more reliable than any single benchmark number: compress at boundaries, parallelize reading not writing, budget explicitly, verify citations separately.

### Gaps
- Quantitative data on citation accuracy / hallucinated-citation rates of 2026 commercial systems was not retrieved (DeepResearch Bench and DeepResearch Bench II papers contain such data but were only read at abstract level).
- Per-dimension failure breakdown from DeepResearch Bench II (recall vs analysis vs presentation) was not available on the abstract page.
- No public per-report cost figures for commercial deep research products in 2026 were found beyond GPT Researcher's self-reported numbers.

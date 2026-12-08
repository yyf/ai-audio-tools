# Daily sound scout — automation spec

> **Status:** Active
>
> Defines a **GitHub Actions** workflow for discovering new audio/music/speech
> AI repositories and proposing README additions via pull request only.
> Runs on GitHub-hosted runners — no Cursor Cloud Agent, no local machine.

---

## Document conventions

### Tables

Use fixed-width ASCII tables inside fenced `text` blocks — not markdown pipe
tables (`| a | b |`). Pipe tables wrap poorly in narrow editor panes.

**Rules:**

- **Max width** — 79 characters per line (fits common editor/terminal panes)
- **Label column** — 13 characters, left-aligned
- **Value column** — 60 characters; wrap at word boundaries
- **Continuations** — empty label cell; indent wrapped text in value column
- **Separators** — box drawing: `+`, `-`, `|`
- **No pipe tables** — do not use `| a | b |` in this spec (PR templates excepted)

---

## Overview

```text
+-------------+-------------------------------------------------------------+
| Field       | Value                                                       |
+-------------+-------------------------------------------------------------+
| Name        | Daily sound scout                                             |
| Purpose     | Find new high-quality audio/music/speech AI repos; propose  |
|             | README additions via PR when at least one high-quality        |
|             | candidate is found                                            |
| Repo        | yyf/ai-audio-tools (this project only)                        |
| Base branch | main                                                          |
| Bot branch  | bot/daily-candidates-YYYY-MM-DD                               |
| Schedule    | Weekdays 9:00 AM America/Los_Angeles (GitHub Actions cron)    |
| Runner      | GitHub-hosted ubuntu-latest                                   |
| Script      | automation/scout.py (rule-based, no LLM)                      |
| Outcome     | Silent exit when zero high-quality finds; otherwise one PR    |
|             | with scored candidates for maintainer merge                   |
+-------------+-------------------------------------------------------------+
```

---

## GitHub Actions execution

```text
+-------------+-------------------------------------------------------------+
| Component   | Where                                                       |
+-------------+-------------------------------------------------------------+
| Workflow    | .github/workflows/daily-sound-scout.yml                       |
| Scheduled   | GitHub Actions cron (weekdays)                                |
| run         |                                                             |
| Discovery   | automation/scout.py + GitHub Search API                     |
| Queries     | automation/queries.json                                     |
| Review      | GitHub PR UI (maintainer only)                              |
| and merge   |                                                             |
+-------------+-------------------------------------------------------------+
```

**Prerequisites before first run:**

- [ ] This file and workflow committed on `main`
- [ ] Branch protection on `main` (PR required, no force push, maintainer approval)
- [ ] Actions enabled for the repo (Settings → Actions)
- [ ] Workflow permissions: **Read and write** + **Allow GitHub Actions to
      create and approve pull requests** (Settings → Actions → General)
- [ ] Manual dry run via **Actions → Daily sound scout → Run workflow**

**One-time repo setting (required for PR creation):**

GitHub → **Settings → Actions → General → Workflow permissions**

1. Select **Read and write permissions**
2. Check **Allow GitHub Actions to create and approve pull requests**
3. Save

Without step 2, the workflow can push the bot branch but fails with HTTP 403
when opening the PR.

**Manual dry run:**

1. GitHub → **Actions** → **Daily sound scout** → **Run workflow**
2. Zero finds → green run, no PR (expected most days)
3. One or more finds → bot branch + PR with confidence/category table
4. Close test PR without merging if undesired

---

## Strict capability rules (non-negotiable)

### 1. Project scope only

```text
+---------------------------+-----------------------------------------------+
| Allowed                   | Forbidden                                     |
+---------------------------+-----------------------------------------------+
| Read/write README in this | Modify other repositories                     |
| repo on a bot branch only |                                             |
| Read automation/queries.  | Clone or execute external repo code           |
| json, automation/rejected |                                             |
| .md, this spec            |                                             |
| GitHub Search API         | Private repo inventory, unscoped org sweeps   |
| (read-only)               |                                             |
| Open/close PRs in this    | Push to main, merge PRs, delete main history  |
| repo only                 |                                             |
+---------------------------+-----------------------------------------------+
```

### 2. Search scope — GitHub only, bounded

**v1 discovery:** GitHub repository search **only** via `automation/scout.py`.
No Hugging Face, arXiv, web crawls, or LLM calls.

**Search limits (hard caps per run):**

```text
+-------------+-------------------------------------------------------------+
| Limit       | Value                                                       |
+-------------+-------------------------------------------------------------+
| GitHub      | <= 6 queries (automation/queries.json)                      |
| search      |                                                             |
| Results per | <= 10 repos per query                                       |
| query       |                                                             |
| Max         | <= 30 unique candidates total                               |
| candidates  |                                                             |
| Star floor  | stars:>10 (recency filtered in script)                      |
| Time window | pushed within last 90 days (script-side filter)             |
| Crawl depth | No pagination beyond caps, no link following                |
+-------------+-------------------------------------------------------------+
```

### 3. README — never overwrite without approval

```text
+-------------+-------------------------------------------------------------+
| Rule        | Behavior                                                    |
+-------------+-------------------------------------------------------------+
| Never edit  | All README changes on bot/daily-candidates-YYYY-MM-DD only    |
| main        |                                                             |
| Never merge | Workflow opens PR; maintainer merges manually                 |
| Never       | No force-push to main                                       |
| force-push  |                                                             |
| Approval =  | README on main changes only after PR merge                  |
| merge       |                                                             |
| Zero finds  | No branch, no README write, no PR                           |
+-------------+-------------------------------------------------------------+
```

### 4. Workflow permissions — least privilege

```text
+-------------+-------------------------------------------------------------+
| Enabled     | Disabled / not used                                           |
+-------------+-------------------------------------------------------------+
| GITHUB_TOKEN| Auto-merge                                                    |
| contents:   | Push to main                                                  |
| write       | External API keys / LLM secrets                               |
| pull-       | Slack, email, issue creation                                  |
| requests:   | Cursor Cloud Agent                                            |
| write       |                                                             |
+-------------+-------------------------------------------------------------+
```

**Recommended branch protection on `main`:**

- Require maintainer approval before merge
- Block force pushes
- Require PR for all changes

---

## Discovery and quality logic

### Pipeline (`automation/scout.py`)

1. Load `README.md` → normalized GitHub URL dedupe set
2. Load optional `automation/rejected.md` skip list
3. Run bounded searches from `automation/queries.json` (Commercial OK
   topics; Pipelines; LoRA; Local; Latency; Conditioning adapters/
   signals; Model Types by architecture; then foundation / general)
4. Rule-based **confidence** score (0–100) and **category** assignment
   (domain-first ToC matching), plus **license tier** from GitHub SPDX
5. Keep candidates with confidence **≥ 55**, category score
   **≥ MIN_CATEGORY_SCORE (7)**, description length
   **≥ MIN_DESCRIPTION_LEN**, and no **NEGATIVE_KEYWORDS** hit
6. Route **Pipelines** → **LoRA** → **Local** → **Latency** →
   **Conditioning** → **Model Types** → **Commercial OK**; reserve
   matching `MIN_*_PR_SLOTS`, then **MIN_MODEL_PR_SLOTS**
7. **If count = 0 →** exit 0 (no PR)
8. **If count ≥ 1 →** close open `bot/daily-candidates-*` PRs, create bot
   branch, insert README lines, push, open PR

### Category paths (must match README)

```
Commercial OK > Model
Pipelines     > Applications
LoRA          > Applications
Local         > Model
Latency       > Realtime | Non-realtime
Conditioning  > Adapters | Signals
Model Types   > Diffusion | Autoregressive | Flow | GAN | Codec | Other
Audio  > Benchmark | Dataset | Annotation | Model | Security | Framework
Music  > Model | Benchmark | Analysis | Production | Generation
Speech > Model | Benchmark | Recognition | Production | Synthesis
```

Category assignment is **domain-first** then subsection (see
`DOMAIN_SIGNALS` / `SUBSECTION_SIGNALS` in `automation/scout.py`):

1. Score Audio / Music / Speech from name, description, and topics
   (weighted phrases; short tokens use word boundaries)
2. Within the winning domain, score the README subsection
3. **Model gate:** `Audio|Music|Speech > Model` only if subsection score
   ≥ `MIN_MODEL_SECTION_SCORE` (foundation / pretrained / language-model
   signals). Task toolkits stay in Recognition, Synthesis, Generation, etc.
4. Skip candidates with category score `< MIN_CATEGORY_SCORE` (weak ToC fit)
5. Soft negatives reduce cross-domain false positives (e.g. TTS demoting Music)
6. Hard reject via `NEGATIVE_KEYWORDS` (discord bots, music players,
   homelab, quiz apps, generic LLM UIs, etc.) before scoring
7. Bonus via `TOPIC_BONUS` when GitHub topics match curated tags
8. **License tiers (Commercial OK / featured demos):** all tiers are
   eligible and **labeled** on README/PR lines:
   - **friendly → "Commercial OK"** — MIT, Apache-2.0, BSD-2/3, ISC,
     Unlicense, 0BSD, CC0 (preferred in ranking)
   - **ok_with_care → "OK with care"** — CC-BY-4.0, MPL-2.0, LGPL
   - **restricted → "Restricted"** — GPL/AGPL, CC-BY-NC, CC-BY-SA, RAIL /
     research-only, unknown / TBD / gated dual-license
   - Topics: `AUDIO_INDUSTRY_CONFERENCE_TOPICS` in `scout.py`, derived from
     [yyf/music-technology-conferences](https://github.com/yyf/music-technology-conferences)
     (`CONFERENCE_TOPICS_SOURCE`). Sections mirror that README (NIME, ICMC/
     SMC/TENOR, DAFx, ISMIR/DCASE + AI music, ICASSP/WASPAA/Interspeech,
     LAC, WAC/IS2, ADC, AES). Update the set when that list changes.
   - Note: repo license ≠ weights — verify weight terms
9. **Pipelines (AI audio pipelines):** route when
   `pipeline_chain_score` ≥ `MIN_PIPELINE_SCORE` (voice agents, music
   creation / production, sound design, film, gaming, realtime, meeting
   tools; ideally 2+ capability families). Prefer emerging + popular.
10. **LoRA (AI audio adapters):** route when `lora_score` ≥
    `MIN_LORA_SCORE` (LoRA/PEFT + audio/speech/music context). Rank by
    stars then last push.
11. **Local (on-device / macOS):** route when `local_run_score` ≥
    `MIN_LOCAL_SCORE` (local/MLX/macOS/quantized + audio/video/multimodal
    context). PR table lists stars, accel (MLX/CUDA/CPU), OS, min HW,
    RAM, disk — heuristics from description/topics (verify README).
12. **Latency (realtime vs non-realtime):** route when
    `latency_mode_score` ≥ `MIN_LATENCY_SCORE` with audio/music/speech
    modality. Rank by **stars → stars/days-since-release → forks**. PR
    table: repo, mode, stars, ★/day, forks, accel (CUDA only /
    MLX-compatible), description.
13. **Conditioning (adapters & signals):** route when
    `conditioning_score` ≥ `MIN_CONDITIONING_SCORE` — Adapters
    (ControlNet / T2I-Adapter / IP-Adapter / audio counterparts) or
    Signals (chroma, structure, captions, melody/MIDI, reference audio).
14. **Model Types (architecture):** route when `classify_model_arch`
    ≥ `MIN_MODEL_TYPE_SCORE` into Diffusion / Autoregressive / Flow /
    GAN / Codec / Other (audio/music/speech modality required).
15. **Latest & popular (models):** dedicated PR section for
   Audio|Music|Speech > Model ordered by stars then last push. Soft
   preference via `PRODUCTION_APPLICATION_SIGNALS` after
   popularity/recency.

Fallback subsection when domain is clear but subsection is weak (never Model):
`Audio>Framework`, `Music>Analysis`, `Speech>Recognition`.

### Confidence scoring (rule-based)

```text
+-------------+-------------------------------------------------------------+
| Score       | Meaning                                                     |
+-------------+-------------------------------------------------------------+
| 90-100      | Strong fit; merge with little or no edit                    |
| 70-89       | Good fit — PR body "Keep" band (≥ KEEP_THRESHOLD)           |
| 55-69       | Borderline — PR body "Review" band; scrutinize              |
| < 55        | Skip                                                        |
+-------------+-------------------------------------------------------------+
```

**Score inputs (ToC-weighted):** category fit (primary), GitHub topic bonus,
description quality, recency, stars (secondary), notable org. Search queries
do **not** use `pushed:` filters; recency is enforced in `score_repo()`.

**High-quality bar (≥ 55):** in-scope, deduped, not archived/fork, no
negative-keyword hit, description ≥ 15 chars, ToC fit ≥ 7, passes
confidence threshold. PR selection ranks by ToC score then confidence and
caps at `MAX_PER_SECTION` (3) per Domain > Subsection.

---

## PR format (when threshold met)

**Title:** `Daily candidates: YYYY-MM-DD (N entries, conf ≥55)`

**README diff:** only entries with confidence ≥ 55:

```markdown
- [Name](url): short description
```

**PR body:** **Commercial OK** (License + Tier columns), **Pipelines**,
**LoRA**, **Latest & popular models**, then Keep/Review; plus entry
details and skipped list.

**Footer:** `This PR is proposal-only. Do not auto-merge.`

---

## When threshold is not met (zero finds)

- **No PR**
- **No branch**
- **No README changes**
- Workflow completes successfully; see Actions log for skipped summary

---

## Repository files

```text
+-------------+-------------------------------------------------------------+
| File        | Role                                                        |
+-------------+-------------------------------------------------------------+
| automation/ | This spec — policy and configuration reference              |
| SPEC.md     |                                                             |
| automation/ | Rule-based scout script                                     |
| scout.py    |                                                             |
| automation/ | Search query templates (recency filtered in scout.py)       |
| queries.json|                                                             |
| automation/ | Optional: repos to never suggest again                      |
| rejected.md |                                                             |
| .github/    | Scheduled + manual workflow                                 |
| workflows/  |                                                             |
| daily-sound-|                                                             |
| scout.yml   |                                                             |
+-------------+-------------------------------------------------------------+
```

---

## Explicit deny list

The workflow and script must **never**:

- Auto-merge or approve its own PR
- Push directly to `main`
- Edit `README.md` on `main` without an open PR
- Use non-GitHub discovery or LLM scoring
- Clone external repos or run their code
- Exceed search caps in `queries.json` / `scout.py`
- Create secrets in the repo

---

## v1 configuration (locked)

```text
+-------------+-------------------------------------------------------------+
| Setting     | Value                                                       |
+-------------+-------------------------------------------------------------+
| Execution   | GitHub Actions only (no Cursor Cloud Agent)                 |
| Discovery   | GitHub search API, script-only scoring                        |
| Star floor  | stars:>10 in search; recency in script                      |
| Recency     | 90 days (pushed), enforced in scout.py                       |
| window      |                                                             |
| PR          | >= 1 high-quality find (confidence >= 55)                   |
| threshold   |                                                             |
| ToC floor   | category score >= 7 (MIN_CATEGORY_SCORE)                    |
| Desc floor  | description length >= 15 (MIN_DESCRIPTION_LEN)                 |
| Negatives   | NEGATIVE_KEYWORDS hard-skip before scoring                    |
| Topics      | TOPIC_BONUS adds confidence when GitHub topics match          |
| Section cap | <= 3 entries per Domain > Subsection (MAX_PER_SECTION)        |
| Commercial  | Topics incl. sound effects; reserve <= 2; all licenses       |
| OK          | labeled (prefer MIT/Apache in rank)                           |
| Pipelines   | Speech/music/film/gaming/realtime pipelines; reserve <= 2   |
| LoRA        | Audio LoRA/PEFT; reserve <= 2; rank stars then last push    |
| Local       | On-device/macOS/MLX A/V models; reserve <= 2; HW heuristics  |
| Latency     | Realtime vs non-realtime; stars→★/day→forks; CUDA/MLX table |
| Conditioning| Adapters (ControlNet/IP-Adapter…) + Signals; reserve <= 2   |
| Model Types | Diffusion/AR/Flow/GAN/Codec/Other; reserve <= 2             |
| Model focus | Reserve <= 2 Audio|Music|Speech Model; stars then last push |
| Keep band   | confidence >= 70 highlighted separately in PR body            |
| Max per PR  | 16 (… → Latency → Conditioning → Model Types → models)      |
| Queries     | <= 18 (MAX_QUERIES)                                           |
| Schedule    | Weekdays ~9:00 AM America/Los_Angeles (cron 17:00 UTC)       |
| Stale bot   | Close open bot/daily-candidates-* PRs before new one        |
| PRs         |                                                             |
| Sub-        | Silent success exit (zero finds)                            |
| threshold   |                                                             |
| runs        |                                                             |
| Notifications| PR only (GitHub)                                           |
+-------------+-------------------------------------------------------------+
```

> **Note:** Confidence floor is ≥ 55 and ToC floor is ≥ 7 to cut borderline
> PR noise. Tune `HIGH_QUALITY_THRESHOLD`, `MIN_CATEGORY_SCORE`,
> `NEGATIVE_KEYWORDS`, `TOPIC_BONUS`, `MAX_PER_SECTION`, and
> `automation/queries.json` together.

> **Note:** Cron is UTC-only on GitHub. `0 17 * * 1-5` ≈ 9:00 AM PST /
> 10:00 AM PDT. Adjust workflow cron if needed.

---

## Tuning

- **Queries:** edit `automation/queries.json` (max 18 used; prefer quoted
  phrases; featured bands first)
- **Keywords / scoring / licenses:** edit `DOMAIN_SIGNALS`,
  `SUBSECTION_SIGNALS`, `NEGATIVE_KEYWORDS`, `TOPIC_BONUS`,
  `FRIENDLY_LICENSES`, `PIPELINE_CHAIN_SIGNALS`, `LORA_SIGNALS`,
  `LOCAL_RUN_SIGNALS`, `LATENCY_*_SIGNALS`,
  `CONDITIONING_*_SIGNALS`, `MODEL_TYPE_SIGNALS`, and scoring in
  `automation/scout.py`
- **Reject list:** add URLs to `automation/rejected.md`
- **Threshold / caps:** constants at top of `automation/scout.py`
  (`MIN_CATEGORY_SCORE`, `MIN_MODEL_SECTION_SCORE`, `MIN_MODEL_PR_SLOTS`,
  `MIN_COMMERCIAL_OK_PR_SLOTS`, `MIN_PIPELINE_PR_SLOTS`,
  `MIN_PIPELINE_SCORE`, `MIN_LORA_PR_SLOTS`, `MIN_LORA_SCORE`,
  `MIN_LOCAL_PR_SLOTS`, `MIN_LOCAL_SCORE`, `MIN_LATENCY_PR_SLOTS`,
  `MIN_LATENCY_SCORE`, `MIN_CONDITIONING_PR_SLOTS`,
  `MIN_CONDITIONING_SCORE`, `MIN_MODEL_TYPE_PR_SLOTS`,
  `MIN_MODEL_TYPE_SCORE`, `HIGH_QUALITY_THRESHOLD`, `MAX_PER_SECTION`, …)

---

## Changelog

```text
+------------+--------------------------------------------------------------+
| Date       | Change                                                       |
+------------+--------------------------------------------------------------+
| 2026-08-27 | Initial draft (Cursor Automation)                            |
| 2026-08-27 | v1 hardening: GitHub-only, threshold >=1, stars>30           |
| 2026-08-27 | ASCII fixed-width tables                                     |
| 2026-08-27 | Switched to GitHub Actions + automation/scout.py; removed    |
|            | Cursor Cloud Agent path                                      |
| 2026-08-27 | Loosen filters: confidence >=60, 30-day recency, scoring   |
| 2026-08-27 | Fix empty search (drop pushed: from queries); floor >=40,  |
|            | 90-day recency, stars>10                                    |
| 2026-08-27 | Fix GHA PR 403: split PR step, cap 10 entries, docs for     |
|            | workflow permissions setting                                  |
| 2026-09-02 | Domain-first ToC categorization; skip weak category fits;   |
|            | word-boundary matching for short tokens                       |
| 2026-09-09 | Relevance harden: conf >=55, ToC >=7, NEGATIVE_KEYWORDS,    |
|            | tighter quoted search queries                                  |
| 2026-09-14 | ToC-weighted scoring, topic bonus, section cap, desc floor, |
|            | Keep/Review PR bands, expanded negatives                      |
| 2026-09-14 | PR body tables include original GitHub description            |
| 2026-09-21 | Add Music/Speech Model (+ Audio Framework) ToC paths; gate   |
|            | Model sections to foundation/pretrained/LLM-style repos only  |
| 2026-10-16 | Latest-models daily task: dedicated query, reserved PR slots, |
|            | and PR body section for Audio|Music|Speech > Model            |
| 2026-10-16 | Soft-prefer models with music/film/gaming/new-media           |
|            | production upside in query #1, scoring, and PR ordering       |
| 2026-10-22 | Dedicated PR section for latest & popular Audio/Music/Speech  |
|            | models (stars + last push columns; Keep/Review are non-model) |
| 2026-10-22 | Commercial OK section + scout: friendly-license filter,       |
|            | topic MIT/Apache queries, featured-demos PR band              |
| 2026-10-22 | Commercial OK speech coverage: ASR/STT + TTS + translation    |
|            | and related speech topics (not TTS-only)                      |
| 2026-10-24 | Pipelines section + scout: multi-model chaining apps that     |
|            | solve real-world problems (emerging + popular PR band)        |
| 2026-11-09 | Commercial OK: sound-effects topics; label all licenses       |
|            | (no GPL/NC skip). Pipelines broadened (music/film/gaming/     |
|            | realtime). LoRA focus band for AI audio adapters              |
| 2026-11-09 | Commercial OK topics → AES/ADC-style industry surface         |
|            | (acoustics, spatial, DSP, game/automotive, …) for review      |
| 2026-11-09 | Conference topics keyed off yyf/music-technology-conferences  |
|            | (NIME→AES sections as source of truth)                        |
| 2026-05-02 | Local band: on-device / macOS / MLX A/V / multimodal models; |
|            | HW heuristic PR table (accel/OS/RAM/disk); gguf/ollama allowed|
| 2026-05-08 | Latency band: realtime vs non-realtime A/M/S models; rank    |
|            | stars → ★/day → forks; CUDA only / MLX-compatible PR table  |
| 2026-05-08 | Conditioning band (ControlNet/IP-Adapter + chroma/captions)  |
|            | and Model Types band (Diffusion/AR/Flow/GAN/Codec/Other)     |
+------------+--------------------------------------------------------------+
```

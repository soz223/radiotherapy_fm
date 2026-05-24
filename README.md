# Mayo-RT-VFM

> **Pan-cancer Radiotherapy Vision Foundation Model.**
> 2.2B params (VoCo-H 1.2B CT + Triad-L ~1B MRI), continued-pretrained on Mayo + TCIA pan-cancer RT data with Δt-Siamese MAE. Five task heads on top: lesion seg, OAR seg, dose prediction, replan classification, recurrence + toxicity outcome.
> **No LLM. Pure vision.**

---

## 30-second context for the next AI assistant

If you are a fresh Claude Code instance picking this up: **read [`CLAUDE.md`](CLAUDE.md) first.** It contains the project rules, conventions, hardware budget, and forbidden actions. Then come back here.

If you are a human reviewer: this README is your entry point.

## What this project is

A radiation oncology PhD student at Mayo Clinic has access to ~3-10k longitudinal pan-cancer RT patients with planning CT, on-treatment CBCT, follow-up CT/MRI, RT dose plans, and outcome labels. Their advisor wants a **Foundation Model**. Their team's current "FM" effort is RAG-only, which is rejected as insufficient. This project builds a **real trainable** vision FM, with multiple task heads spanning the RT workflow.

## How we got here — conversation summary

This is the condensed timeline of the 2026-05-23 planning session (full docs in [`docs/`](docs/)):

1. **Brief**: build an RT FM that handles lesion seg, OAR seg, registration, dose prediction, per-visit treatment plan, and outcome. User has high-quality longitudinal Mayo RT data + PhD-level curators.
2. **5 broad research subagents** dispatched: (1) medical 3D FMs, (2) longitudinal medical imaging, (3) registration with DL, (4) dose prediction, (5) RT AI landscape and venues. See [`docs/research/0*.md`](docs/research/).
3. **3 proposals** drafted (A: longitudinal RT FM, B: dose-as-input outcome FM, C: failure-mode localizer). See [`docs/proposals/`](docs/proposals/). User initially chose B for speed.
4. User expanded scope: **add lesion seg, OAR seg, dose prediction, replan classification, plus longitudinal outcome** — basically merging B+ and parts of A.
5. **7 per-module deep-dive subagents** dispatched: M1 backbone, M2 registration, M3 segmentation head, M4 dose head, M5 replan head, M6 longitudinal outcome, M7 radiomics baseline. See [`docs/research/modules/M*.md`](docs/research/modules/).
6. **Three critical corrections came back from per-module surveys**:
   - SuPreM is **OUT** (CC-BY-NC-ND blocks fine-tune derivatives).
   - SynthMorph is brain-MRI-only — **use ANTsPy** for affine on CT/CBCT.
   - On thorax CBCT, classical **ConvexAdam beats every DL submission** (OncoReg 2024). Run uniGradICON + ConvexAdam in parallel, use disagreement as QC channel.
7. User pushed back that 95M-370M felt "too small for an FM". Compute confirmed: **8× H200 single node available for training, more uncertain**.
8. User considered adding an LLM (1 of 4 architectural roles: output head / agent / pretraining supervisor / temporal sequence modeler). After thinking it through, **decided no LLM** — pure vision FM is sufficient for the 6 core tasks, complexity-to-benefit ratio doesn't justify the LLM.
9. **Final locked decisions** (this is what we build):
   - Backbone: VoCo-H (1.2B) + Triad-L (~1B) = 2.2B multimodal vision FM
   - Continued pretraining: Δt-Siamese MAE + cross-cancer MAE + cross-modal contrastive + masked dose modeling
   - 5 task heads on the pretrained backbone
   - Pan-cancer scope (H&N + NSCLC + prostate + others Mayo has)
   - Target venue: Medical Image Analysis (primary) / Nature Communications (stretch)

## File map

```
.
├── README.md                         ← you are here
├── CLAUDE.md                         ← rules + conventions for AI assistant
├── NEXT_STEPS.md                     ← concrete first tasks
├── LICENSE                           ← Apache 2.0
├── .gitignore
├── docs/
│   ├── 00_intake_and_framing.md      ← original user brief + lead-agent framing
│   ├── components_and_stack.md       ← FINAL SPEC (the buildable doc)
│   ├── milestones_w1_to_m2.md        ← week 1 → month 2 deliverables
│   ├── research/
│   │   ├── 01-05_*.md                ← broad survey outputs
│   │   └── modules/
│   │       └── M1-M7_*.md            ← per-component deep dives
│   └── proposals/
│       └── A/B/C + comparison.md     ← project framings explored
├── src/rt_vfm/                       ← Python package (empty, to be written)
├── scripts/                          ← training/eval entrypoints (empty)
├── configs/                          ← YAML configs (empty)
├── tests/                            ← pytest tests (empty)
├── notebooks/                        ← exploration (empty)
├── data/                             ← gitignored, populated locally
└── weights/                          ← gitignored, populated locally
```

## Quick links to the most useful docs

- **The buildable spec**: [`docs/components_and_stack.md`](docs/components_and_stack.md)
- **Week-by-week plan**: [`docs/milestones_w1_to_m2.md`](docs/milestones_w1_to_m2.md)
- **AI assistant rules**: [`CLAUDE.md`](CLAUDE.md)
- **First tasks to start**: [`NEXT_STEPS.md`](NEXT_STEPS.md)

## Status

- Planning: **complete and locked**
- Code: **not started**
- Data inventory: **awaiting Mayo curators**
- IRB amendments: **filed, pending**
- Hardware: **8× H200 single node confirmed for training**

## Authors

- Original planning session: PhD student (soz223) × Claude Opus 4.7, 2026-05-23

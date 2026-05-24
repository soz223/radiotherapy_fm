# CLAUDE.md — instructions for the AI assistant working on this repo

You are picking up the Mayo-RT-VFM project. Read this file in full before doing anything else.

## Project in one sentence

Build a 2.2-billion-parameter pan-cancer radiotherapy vision foundation model (VoCo-H + Triad-L), continued-pretrained on Mayo Clinic + TCIA longitudinal RT data with Δt-Siamese MAE, with five downstream task heads (lesion seg, OAR seg, dose prediction, replan classification, outcome prediction). **No LLM.**

## Status of the project

- ✅ Planning complete; final spec locked (see [`docs/components_and_stack.md`](docs/components_and_stack.md))
- ✅ Week-by-week plan exists (see [`docs/milestones_w1_to_m2.md`](docs/milestones_w1_to_m2.md))
- ❌ No code written yet. You will write it.
- ❌ Mayo data inventory not yet received from curators (BLOCKER for some tasks)
- ❌ IRB amendments filed but not yet approved

## Read in this order before any code

1. [`README.md`](README.md) — project summary + conversation timeline
2. [`docs/components_and_stack.md`](docs/components_and_stack.md) — **the architectural spec**, including locked config, integration diagram, loss recipes, ablation requirements, compute estimate
3. [`docs/milestones_w1_to_m2.md`](docs/milestones_w1_to_m2.md) — week 1-8 execution plan with owners and risks
4. [`NEXT_STEPS.md`](NEXT_STEPS.md) — what to start on, in order
5. [`docs/00_intake_and_framing.md`](docs/00_intake_and_framing.md) — original user brief
6. (As needed when implementing a module) [`docs/research/modules/M*.md`](docs/research/modules/) — per-component deep-dive surveys

## Locked decisions (do NOT change without re-litigating with the user)

| Decision | Value | Rationale source |
|---|---|---|
| LLM | none, pure vision FM | user decision after weighing options |
| CT/CBCT backbone | **VoCo-H** (1.2B, Apache-2.0) | `docs/research/modules/M1_backbone_ct_cbct.md` |
| MRI backbone | **Triad-L** (~1B) | `docs/research/modules/M1_backbone_ct_cbct.md` |
| Pretraining objective | **Δt-Siamese MAE** + cross-cancer MAE + cross-modal contrastive + masked dose modeling | `docs/research/02_longitudinal_medical_imaging.md` |
| Total vision params | ~2.2B | locked |
| Scope | pan-cancer | locked |
| Compute | 8× H200 single node | locked (2-3 nodes uncertain) |
| Registration | preprocessing OUTSIDE the FM, via ANTsPy (rigid+affine) + uniGradICON + ConvexAdam (deformable, both, disagreement as QC) | `docs/research/modules/M2_registration_stack.md` |
| Seg head architecture | two separate SwinUNETR decoders (lesion + OAR), shared encoder, warm-start from VoCo-H/VoComni weights | `docs/research/modules/M3_segmentation_head.md` |
| Dose head | Gronberg-style shared encoder + parallel U-Net decoder, FiLM-conditioned on Rx/fractionation/OAR constraints | `docs/research/modules/M4_dose_head.md` |
| Replan head | small temporal Transformer + Time2Vec + tabular branch (DVH + clinical + Δ-embed) | `docs/research/modules/M5_replan_head.md` |
| Outcome modeling | XGBoost-Cox primary, six separate models, plus DSM multi-task supplementary | `docs/research/modules/M6_longitudinal_outcome.md` |
| Radiomics baseline | PyRadiomics + MIRP, 1130-feature IBSI panel, van Timmeren delta protocol | `docs/research/modules/M7_radiomics_baseline.md` |

## Forbidden actions

- **Do not** add an LLM. The user explicitly decided against this.
- **Do not** use SuPreM weights (CC-BY-NC-ND blocks fine-tune derivatives).
- **Do not** use SynthMorph for CT/CBCT (it's brain-MRI-only; use ANTsPy).
- **Do not** include OpenKBP in backbone pretraining (CC BY-NC-SA contaminates derivative weights).
- **Do not** use TotalSegmentator's UNet as "a foundation model" — it's a task-specific nnUNet.
- **Do not** put registration inside the FM as a learned task (it fights pretraining objectives — see M2 + M3).
- **Do not** start week-3+ tasks before Mayo data inventory CSV arrives.
- **Do not** commit weights, DICOM, or any PHI to git. `data/` and `weights/` are gitignored.

## Style and conventions

- **Chat with the user in Chinese; code, comments, and docs in English.**
- Concise function-level docstrings only when behavior is non-obvious. **No verbose argument-level docstrings.**
- Type hints throughout.
- MONAI for medical imaging primitives; Lightning for training loops where it cleanly fits.
- LoRA via `peft` library.
- Survival modeling: `xgboost>=2.0` Cox primary; `scikit-survival>=0.23` cross-check; `lifelines` for diagnostic plots.
- Linting: ruff + black. Tests: pytest.
- File naming: `snake_case.py`. Module structure: `src/rt_vfm/{data,models,heads,training,eval,registration,baselines}/`.
- **Commit messages**: imperative, ≤72-char subject line, then body if needed.
- **Branches**: feature branches off `main`, PRs with description referencing the docs section being implemented.

## Hardware

- Training: 8× H200 single node confirmed. Use FSDP / DeepSpeed Zero-3 for memory.
- More nodes (16-24 H200) uncertain — design code so it could scale to multi-node but don't assume.
- Storage: TBD; assume large NFS share for now.

## What the user wants from you

The user is a PhD radiation oncology researcher. They are technically literate but not an ML researcher by training. Their preferences (encoded from the planning session):

- **Tell them when something is a bad idea**, candidly. They will redirect.
- **Per-module deep dives before architectural commitment**, not synthesis-speed. If asked to pick a tool, survey 3-5 candidates first.
- **Pragmatic over novel** when both are valid. Reuse existing weights/tools where they work.
- **English code, Chinese chat.** No verbose argument docs.
- **No premature decoration**. Don't ship features beyond what's needed.

## How to start

See [`NEXT_STEPS.md`](NEXT_STEPS.md). Roughly:
1. Confirm with user: did the Mayo data inventory arrive? If no → wait, only do environment setup.
2. Set up Python environment with the locked dependency set.
3. Write the registration pipeline (week 2 milestone).
4. Write smoke tests for VoCo-H weight loading and embedding extraction.
5. Write the Δt-Siamese MAE pretraining script (only after data is curated).

## Open questions the user owes back to you (do not start dependent work until resolved)

1. Mayo data inventory CSV (counts per cancer site, modality, timepoints, outcomes)
2. 8× H200 node access timing (dedicated vs shared, when can use start)
3. Mayo IRB amendment status (PreCT-160K source audit + Mayo internal data FM pretraining)
4. External cohort access status (TCIA HNSCC, NSCLC-Radiomics, Prostate-MRI, etc.)

# NEXT_STEPS.md

Concrete first tasks for the AI assistant picking up this repo. Tasks ordered by dependency.

## Before any coding

- [ ] Read [`README.md`](README.md), [`CLAUDE.md`](CLAUDE.md), [`docs/components_and_stack.md`](docs/components_and_stack.md), [`docs/milestones_w1_to_m2.md`](docs/milestones_w1_to_m2.md). All four.
- [ ] Confirm with user: has Mayo data inventory CSV arrived? Has IRB cleared the VoCo PreCT-160K source-data audit?

## Week 1 — Environment + Smoke Tests (no data dependency)

- [ ] Write `pyproject.toml` with locked deps from `docs/components_and_stack.md` §6
- [ ] Write `README` for local dev setup (Python 3.11, CUDA 12.4+, PyTorch 2.4+)
- [ ] Write `scripts/download_weights.sh` to fetch VoCo-H from HuggingFace into `weights/`
- [ ] Write `src/rt_vfm/models/voco_loader.py` — clean wrapper for `monai.networks.nets.SwinUNETR` loading VoCo-H weights
- [ ] Write `tests/test_voco_loader.py` — verify the encoder loads, accepts a 96³ tensor, returns non-NaN multi-scale features of expected shapes
- [ ] Write `src/rt_vfm/models/triad_loader.py` — wrapper for Triad-L MRI backbone
- [ ] Verify multi-GPU smoke test: load VoCo-H on 4 H200s with FSDP, forward one batch

## Week 2 — Registration Pipeline

Implements [`docs/research/modules/M2_registration_stack.md`](docs/research/modules/M2_registration_stack.md).

- [ ] `src/rt_vfm/registration/affine.py` — ANTsPy rigid + affine wrapper, accepting (moving, fixed) NIfTI paths, returning aligned NIfTI + transform
- [ ] `src/rt_vfm/registration/deformable.py` — uniGradICON wrapper + ConvexAdam wrapper, both run, both DDFs returned
- [ ] `src/rt_vfm/registration/qc.py` — compute voxel-wise disagreement between the two DDFs, save as NIfTI channel
- [ ] `scripts/register_visit.py` — CLI: input planning CT + follow-up scan, output aligned NIfTI + DDF + disagreement
- [ ] `scripts/register_batch.py` — process all patients in a manifest, parallel on CPU + 2 H200
- [ ] Run on a sample of 10 H&N + 10 thorax + 10 pelvis cases. Visual review with user.

## Week 3-4 — Data Curation (BLOCKED on Mayo data inventory)

- [ ] `src/rt_vfm/data/dicom_to_nifti.py` — DICOM → NIfTI per modality (CT, CBCT, MR, RT-Dose, RT-Struct)
- [ ] `src/rt_vfm/data/manifest.py` — build per-patient JSON manifests (planning, visits, dose, masks, outcome)
- [ ] `src/rt_vfm/data/splits.py` — patient-level train/val/test, stratified by cancer site
- [ ] `scripts/curate_mayo.py` — full curation entrypoint
- [ ] `scripts/curate_tcia.py` — TCIA cohort ingestion (HNSCC, NSCLC-Radiomics, etc.)

## Week 5-6 — Δt-Siamese MAE Pretraining (CT only)

Implements the locked pretraining objective. See [`docs/research/02_longitudinal_medical_imaging.md`](docs/research/02_longitudinal_medical_imaging.md) for STAMP reference.

- [ ] `src/rt_vfm/models/dt_mae.py` — Δt-conditioned decoder on top of VoCo-H encoder
- [ ] `src/rt_vfm/training/pretrain_dt_mae.py` — training loop with FSDP, AMP, ZeRO-3
- [ ] `src/rt_vfm/training/losses.py` — masked reconstruction L2 + auxiliary contrastive (same-patient pull, cross-patient push) + dose-delta auxiliary if available
- [ ] `configs/pretrain_dt_mae.yaml` — hyperparameters
- [ ] `scripts/pretrain.py` — entrypoint
- [ ] Linear-probe evaluation harness on held-out HECKTOR Dice and NSCLC OS C-index

## Week 7-8 — Add MRI Triad Branch

- [ ] `src/rt_vfm/models/multimodal_vfm.py` — combine VoCo-H + Triad-L with shared latent projection
- [ ] Cross-modal contrastive loss for paired CT-MRI patient visits
- [ ] `configs/pretrain_multimodal.yaml`
- [ ] Continue training from week-6 checkpoint
- [ ] Save Mayo-RT-VFM v0 at end of week 8

## After Mayo-RT-VFM v0 exists (Month 3+)

These are described in [`docs/components_and_stack.md`](docs/components_and_stack.md). Don't start until v0 checkpoint passes the week-8 review (linear probe ≥ 3-5 points above off-the-shelf VoCo-H).

- [ ] Seg heads (lesion + OAR, two separate SwinUNETR decoders)
- [ ] Dose head (TransDose / Gronberg-style)
- [ ] Replan head (temporal Transformer + tabular branch)
- [ ] Outcome XGBoost-Cox × 6 endpoints
- [ ] Radiomics + XGBoost baseline (PyRadiomics + MIRP, IBSI 1130-feature panel)
- [ ] All required ablations from spec §4
- [ ] External validation on TCIA cohorts
- [ ] Decision curve / net-benefit analysis
- [ ] Paper draft

## Operational notes

- After each milestone, update `docs/milestones_w1_to_m2.md` status table.
- Push to remote frequently; the user reviews via GitHub.
- Open a GitHub issue for any architectural question that needs the user's call.
- Never commit weights, DICOM, or PHI.

## Open questions to confirm with user immediately

1. **Is the Mayo data inventory CSV available yet?** Without it, weeks 3-8 cannot start in earnest.
2. **8× H200 node access — when does active use begin?** Need to know to time the pretrain start.
3. **IRB status?** VoCo PreCT-160K source audit and Mayo internal data FM pretraining authorization.
4. **External cohort access status?** Which TCIA collections are downloaded vs in-flight.
5. **Outcome label definitions?** Are "recurrence", "toxicity grade ≥ 2", "replan event" standardized across cancer sites in the Mayo data?

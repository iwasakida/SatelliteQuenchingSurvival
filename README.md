# Satellite Quenching Survival

[English](README.md) | [日本語 (Japanese)](README.ja.md)

> **Paper (Quick Access):** [**Open Paper PDF (`paper/manuscript.pdf`)**](paper/manuscript.pdf) · [**LaTeX Source (`paper/manuscript.tex`)**](paper/manuscript.tex) · [**Paper & Figure Index (`paper/README.md`)**](paper/README.md) · [**BibTeX (`paper/references.bib`)**](paper/references.bib)

Survival analysis and competing-risks estimation of the quenching hazard function of satellite galaxies in IllustrisTNG (TNG100-1 & TNG300-1) and observational validation with the DESI DR1 BGS Group Catalog.

## Key Results

- **Delayed-then-rapid hazard function**: Across 6,853 at-risk TNG100-1 satellites (973 pre-quenched satellites separated), the instantaneous quenching hazard rises $3.66\times$ from $h(0.3\,\mathrm{Gyr}) = 0.062\,\mathrm{Gyr}^{-1}$ to $0.227\,\mathrm{Gyr}^{-1}$ ($14.0\times$ for gas-rich satellites), and remains robust ($1.81$–$7.71\times$) across all 8 tested definitions.
- **Competing risks**: Non-merger environmental quenching ($k=1$) accounts for **98.2%** (3,134/3,191) of post-infall quenching events, whereas merger-associated quenching ($k=2$, $\pm 0.5\,$Gyr) accounts for **1.8%** (57/3,191).
- **Non-proportional survival modeling**: Schoenfeld residual testing rejects Cox proportional hazards for 4/10 covariates ($p < 0.05$). On an unseen FoF-stratified held-out Test set (255 groups, 1,371 at-risk satellites), `Discrete-Hazard-HGB` achieves Uno's IPCW C-index **0.836** [0.780, 0.855], IBS **0.0968**, mean dynamic AUC **0.928**, and **<2.1%** quintile calibration error across $t = 1$–$6\,$Gyr (outperforming Cox-PH at 0.811 and Constant-Hazard at 0.500).
- **Projected phase-space (PPS) bottleneck**: Restricting from 3D infall properties (F1: 0.836) to $z=0$ 3D (F2: 0.802) incurs $-0.034$ C-index loss (driven primarily by unobserved infall gas fraction, $\Delta C = 0.117$), whereas 3D-to-PPS projection (F3: 0.800, $z=0$ quenched AUROC 0.863) incurs negligible additional loss ($-0.002$).
- **DESI DR1 BGS validation**: Within $R_{\mathrm{proj}}/R_{200} < 1$, DESI (32,163 low-$z$ satellites) and TNG100-1 agree strongly in radial $\times M_{200}$ quenched fraction profiles (Pearson $r = 0.942$), while exposing color-dependent group-finder membership bias beyond $R_{200}$ and at $|\Delta v_{\mathrm{los}}|/\sigma > 1$.
- **TNG300-1 zero-shot external validation**: Evaluated zero-shot across 385 unseen FoF groups including 25 massive clusters (1,550 at-risk satellites), `Discrete-Hazard-HGB` achieves C-index **0.831** [0.817, 0.845] on F1 (vs Cox-PH 0.791 [0.775, 0.807]) and **0.783** on F3.
- **Forward-tracked $z=0.5 \to 0$ survivor-bias audit**: Tracking 1,974 star-forming satellites from $z=0.5$ to $z=0$ with disruption ($k=3$, $\mathrm{CIF}_{\mathrm{disrupt}} = 0.074$) shows backward $z=0$ tracking has a modest **$-3.4$ percentage-point** survivor bias ($0.622$ vs $0.656$).

## Paper and Figures

- [LaTeX Manuscript](paper/manuscript.tex) · [BibTeX](paper/references.bib) · [Paper Overview](paper/README.md)
- [Research Plan & Handoff Protocol](RESEARCH_PLAN.md) · [Progress Log](PROGRESS.txt)
- Figures: [Fig 1](figures/fig01_sample_and_prequenched.pdf) · [Fig 2](figures/fig02_hazard_and_survival.pdf) · [Fig 3](figures/fig03_competing_risks_cif.pdf) · [Fig 4](figures/fig04_model_and_pps_comparison.pdf) · [Fig 5](figures/fig06_calibration_and_importance.pdf) · [Fig 6](figures/fig05_desi_vs_tng_pps.pdf) · [Fig 7](figures/fig07_tng300_and_survivor_bias.pdf)

## Reproduction

```sh
uv sync --locked --python 3.12
uv run --locked pytest tests/test_survival_labels.py -v

# 1. Fetch IllustrisTNG data (requires TNG_API_KEY in .env.tng)
uv run --locked --env-file .env.tng python scripts/01_inventory.py --fetch
uv run --locked --env-file .env.tng python scripts/04_fetch_full_mpb.py --workers 12

# 2. Core survival analysis, model comparison, PPS experiment, and diagnostics
uv run --locked python scripts/03_build_survival_table.py
uv run --locked python scripts/05_make_splits.py
uv run --locked python scripts/06_nonparametric_hazard.py --split all
uv run --locked python scripts/07_train_survival_models.py --n-boot 500
uv run --locked python scripts/08_projected_phase_space.py --eval-split test --n-boot 500
uv run --locked python scripts/12_deep_diagnostics.py

# 3. External validation (TNG300-1), forward survivor-bias cohort (z=0.5), and DESI BGS check
uv run --locked --env-file .env.tng python scripts/15_tng300_inventory.py --fetch
uv run --locked --env-file .env.tng python scripts/16_tng300_mpb_and_eval.py --fetch --workers 12
uv run --locked --env-file .env.tng python scripts/17_z05_forward_cohort.py --fetch --workers 12
uv run --locked python scripts/09_desi_validation.py
uv run --locked python scripts/13_desi_pps_audit.py

# 4. Regenerate all figures and verify manuscript numbers
uv run --locked python scripts/10_make_figures.py
uv run --locked python scripts/14_verify_manuscript.py
```

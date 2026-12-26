# SatelliteQuenchingSurvival

**Estimating the Quenching Hazard Function of Satellite Galaxies via Survival Analysis, Competing Risks, and Projected Phase-Space Limits**

**English** | [日本語 (Japanese)](README.ja.md)

> **Paper (Quick Access):** [**Open Manuscript PDF (`paper/manuscript.pdf`)**](paper/manuscript.pdf) · [LaTeX Source (`paper/manuscript.tex`)](paper/manuscript.tex) · [Figures & Tables (`paper/README.md`)](paper/README.md) · [BibTeX (`paper/references.bib`)](paper/references.bib)

![Nonparametric Kaplan-Meier survival curves and Gaussian kernel-smoothed quenching hazard functions stratified by host halo mass and infall stellar mass](figures/fig02_hazard_and_survival.png)

---

## Data Used

- **IllustrisTNG TNG100-1 satellite cohort**: **7,826** $z=0$ satellite galaxies ($\log_{10}(M_\star/M_\odot) \ge 9.0$, host $\log_{10}(M_{200,\mathrm{crit}}/M_\odot) \ge 12.0$) tracked along SubLink main progenitor branches across 1,277 FoF groups. Separating **973** pre-quenched satellites (12.4%) leaves **6,853** at-risk star-forming satellites (3,191 post-infall quenching events; 3,662 right-censored at $z=0$).
- **FoF-group-stratified split**: Strict halo-independent 60/20/20 split by host $M_{200}$ bin—Train (766 FoF / 4,068 at-risk), Validation (256 FoF / 1,414 at-risk), and one-shot Held-out Test (255 FoF / 1,371 at-risk).
- **External & observational validation**:
  - **DESI DR1 BGS Group Catalog**: **32,163** low-redshift ($0.01 \le z \le 0.10$) observed satellites in projected phase space.
  - **TNG300-1 external test**: **1,550** at-risk satellites across **385** unseen FoF groups (including 25 massive clusters) in a $20.5\times$ larger volume.
  - **$z=0.5 \to 0$ forward cohort**: **1,974** star-forming satellites tracked forward in time to quantify disruption/merger survivor bias.

## Methodology

- **Nonparametric hazard & competing risks**: Estimates star-forming survival $S(t)$ (Kaplan–Meier), reflection-corrected Gaussian kernel-smoothed instantaneous hazard $h(t)$ ($\sigma_t = 0.6\,$Gyr), and Aalen–Johansen cumulative incidence functions (CIF) separating non-merger environmental quenching ($k=1$) from merger-associated quenching ($k=2$, $\pm 0.5\,$Gyr) and forward disruption ($k=3$).
- **Non-proportional survival modeling**: Benchmarks `Baseline-Exp`, `Weibull-AFT`, `LogNormal-AFT`, `Cox-PH` (with Schoenfeld residual testing), `RSF`, `GBSA`, and a person-period **`Discrete-Hazard-HGB`** model ($K=20$ bins of $0.5\,$Gyr) allowing $h(t \mid \mathbf{x})$ shape and delay timescale to vary freely with host mass, gas fraction, and stellar mass.
- **3D-to-PPS information-loss hierarchy**: Evaluates nested feature sets **F1** (3D + infall physics, 10 features), **F2** ($z=0$ 3D phase space, 4 features), and **F3** (observable projected phase space $(R_{\mathrm{proj}}/R_{200}, |\Delta v_{\mathrm{los}}|/\sigma)$, 4 features) using Uno's IPCW C-index, Integrated Brier Score (IBS), dynamic $\mathrm{AUC}(t)$, quintile calibration, and 500 FoF-group cluster-bootstrap resamples.

## Key Findings

![Observational validation comparing satellite quenched fraction profiles across projected radius and halo mass between TNG100-1 and DESI DR1 BGS](figures/fig05_desi_vs_tng_pps.png)

- **Robust delayed-then-rapid hazard**: Across 6,853 at-risk satellites, instantaneous hazard rises **$3.66\times$** from $h(0.3\,\mathrm{Gyr}) = 0.062\,\mathrm{Gyr}^{-1}$ to $0.227\,\mathrm{Gyr}^{-1}$ (**$14.0\times$** for gas-rich satellites) and stays rising (**$1.81$–$7.71\times$**) across all 8 tested definitions.
- **Environment dominates over mergers**: Non-merger environmental quenching ($k=1$) accounts for **98.2%** (3,134/3,191) of post-infall quenching events vs. **1.8%** (57/3,191) for merger-associated quenching ($k=2$).
- **Non-proportional ML models win with tight calibration**: Schoenfeld residuals reject Cox-PH for 4/10 covariates ($p < 0.05$). On unseen FoF Test, `Discrete-Hazard-HGB` achieves Uno's IPCW C-index **0.836** $[0.780, 0.855]$, IBS **0.0968**, mean dynamic AUC **0.928**, and **$<2.1\%$** quintile calibration error across $t=1$–$6\,$Gyr (vs. Cox-PH **0.811**, Constant-Hazard **0.500**).
- **Infall gas fraction—not 2D projection—is the bottleneck**: Moving from F1 (0.836) to $z=0$ 3D F2 (0.802) drops C-index by $-0.034$ (driven by unobserved $f_{\mathrm{gas,infall}}$, $\Delta C = 0.117$), whereas 3D-to-PPS projection (F3: **0.800**, $z=0$ quenched AUROC **0.863**) adds negligible loss (**$-0.002$**).
- **DESI DR1, TNG300-1, and survivor-bias checks**: Within $R_{\mathrm{proj}}/R_{200} < 1$, DESI and TNG100-1 agree strongly (Pearson **$r = 0.942$**), while exposing color-dependent group-finder bias beyond $R_{200}$. Zero-shot TNG300-1 evaluation achieves C-index **0.831** $[0.817, 0.845]$ on F1 (vs. Cox-PH 0.791) and **0.783** on F3; forward $z=0.5 \to 0$ tracking ($\mathrm{CIF}_{\mathrm{disrupt}} = 0.074$) shows only **$-3.4$ pp** backward survivor bias ($0.622$ vs. $0.656$).

## Repository Structure & Reproduction

| Path | Contents |
| --- | --- |
| [`paper/`](paper/) | Manuscript PDF (`manuscript.pdf`), LaTeX source (`manuscript.tex`), `references.bib`, and `README.md` |
| [`scripts/`](scripts/) | TNG100-1/TNG300-1/forward-cohort fetch, survival & competing-risks modeling, DESI validation, figure generation, and automated manuscript verification (`01_`–`17_`) |
| [`figures/`](figures/) & [`tests/`](tests/) | Publication PDF/PNG figures (Figs. 1–7) and unit tests (`tests/test_survival_labels.py`) |

```sh
uv sync --locked --python 3.12
uv run --locked pytest tests/test_survival_labels.py -v
# Requires TNG_API_KEY in .env.tng for raw IllustrisTNG fetches (scripts/01_, 04_, 15_, 16_, 17_)
uv run --locked python scripts/03_build_survival_table.py
uv run --locked python scripts/05_make_splits.py
uv run --locked python scripts/06_nonparametric_hazard.py --split all
uv run --locked python scripts/07_train_survival_models.py --n-boot 500
uv run --locked python scripts/08_projected_phase_space.py --eval-split test --n-boot 500
uv run --locked python scripts/10_make_figures.py
uv run --locked python scripts/14_verify_manuscript.py
```

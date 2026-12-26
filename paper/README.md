# Paper and Figures

- [LaTeX Manuscript](manuscript.tex) · [BibTeX References](references.bib) · [Project README](../README.md)
- Note: No local `pdflatex` / `tectonic` binary is installed on this Mac mini; `manuscript.tex` + `references.bib` + `../figures/*.pdf` are ready to compile directly on Overleaf or any standard TeX Live installation (`pdflatex manuscript && bibtex manuscript && pdflatex manuscript && pdflatex manuscript`).

| Figure | File | Description |
| --- | --- | --- |
| Fig. 1 | [fig01_sample_and_prequenched.pdf](../figures/fig01_sample_and_prequenched.pdf) | TNG100-1 satellite sample ($N=7,826$) and pre-quenched fraction at infall |
| Fig. 2 | [fig02_hazard_and_survival.pdf](../figures/fig02_hazard_and_survival.pdf) | Kaplan–Meier survival $S(t)$ and smoothed hazard $h(t)$ by $M_{200}$ and $M_\star$ |
| Fig. 3 | [fig03_competing_risks_cif.pdf](../figures/fig03_competing_risks_cif.pdf) | Aalen–Johansen CIF for environmental ($k=1$) vs merger-associated ($k=2$) quenching |
| Fig. 4 | [fig04_model_and_pps_comparison.pdf](../figures/fig04_model_and_pps_comparison.pdf) | Held-out Test comparison (C-index & IBS with 95% FoF-bootstrap CI) across F1–F3 |
| Fig. 5 | [fig06_calibration_and_importance.pdf](../figures/fig06_calibration_and_importance.pdf) | Held-out Test quintile calibration, permutation feature importance, and learned $h(t \mid \mathbf{x})$ |
| Fig. 6 | [fig05_desi_vs_tng_pps.pdf](../figures/fig05_desi_vs_tng_pps.pdf) | TNG100-1 Test vs DESI DR1 BGS radial quenched fraction profiles and $R_{200}$ boundary |
| Fig. 7 | [fig07_tng300_and_survivor_bias.pdf](../figures/fig07_tng300_and_survivor_bias.pdf) | Zero-shot TNG300-1 external validation (385 groups / 25 clusters) and $z=0.5 \to 0$ forward survivor-bias audit |

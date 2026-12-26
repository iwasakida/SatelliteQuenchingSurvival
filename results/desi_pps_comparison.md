# DESI DR1 BGS vs TNG100-1 Projected Phase Space Validation

- DESI BGS Z_ASSIGNED_FLAG distribution: {0: 1770848, -3: 177293, 1: 114056, 2: 44022, 3: 27340, -1: 21528, 4: 20185, 5: 16272, 6: 13767, 7: 12503, 8: 11618, -2: 309}
- DESI low-z ($0.01 \le z \le 0.10$, $\log M_{\text{halo}} \ge 12.0$, $\log M_\star \ge 9.0$) satellites: **32,163** across **10,722** groups
- DESI overall satellite quenched fraction: **59.2%** (within $R/R_{200} < 1$: **54.9%**)
- TNG100-1 (tng_pps_quenched_pred_test) overall satellite quenched fraction: **53.9%** (within $R/R_{200} < 1$: **60.3%**)
- **Radial $\times M_{200}$ consistency ($R/R_{200} < 1$, 12 bins)**: Pearson $r = **0.942**$, MAE = **0.131**
- **2D PPS consistency ($R/R_{200} < 1$, 16 cells)**: Pearson $r = **-0.611**$, MAE = **0.160**
- Full range including $R/R_{200} \ge 1$ (24 cells): Pearson $r = -0.806$ (strongly affected by the color-dependent group-finder boundary: DESI BGS assigns $f_Q \to 100\%$ for $R/R_{200} \ge 1.5$).

## Interpretation & Observational Selection Note
Within the virial radius ($R_{\text{proj}} / R_{200} < 1.0$), DESI DR1 BGS and TNG100-1 exhibit strongly consistent halo-mass and radial quenching gradients (e.g., for $\log M_{200} \in [13, 14)$, DESI drops from 71.9% to 55.1% while TNG100-1 drops from 75.5% to 48.4%). Beyond $R_{200}$, the Tinker-style DESI BGS group finder uses color-dependent membership priors that selectively assign quiescent galaxies out to larger radii ($f_Q \approx 76\%$ at $1.0$–$1.5\,R_{200}$ and $100\%$ at $>1.5\,R_{200}$), illustrating why observational validation of simulation hazard models must account for group-finder selection functions.

# Forward-Tracked z=0.5 (Snap 67 -> Snap 99) Survivor-Bias Audit

- Initial star-forming satellites at $z=0.5$ (valid MDB): **1,974** across **640** FoF groups
- Forward outcomes over $\Delta t = 5.18\,$Gyr ($z=0.5 \to 0$):
  - Quenched as satellite ($k=1$): **1,349 (68.3%)**
  - Merged/disrupted while star-forming ($k=3$): **147 (7.4%)**
  - Survived to $z=0$ still star-forming ($k=0$, censored): **478 (24.2%)**
- Overall $z=0$ satellite survival fraction (incl. those quenched before merging later): **1,409/1,974 (71.4%)**

## Survivor Bias Quantification at $\Delta t = 5.0\,$Gyr
- Forward Aalen-Johansen $\mathrm{CIF}_{\mathrm{quench}}(5\,\mathrm{Gyr})$: **0.656**
- Forward Aalen-Johansen $\mathrm{CIF}_{\mathrm{disrupt}}(5\,\mathrm{Gyr})$: **0.074**
- Cause-specific $1 - S_{\mathrm{CS}}(5\,\mathrm{Gyr})$ (disruption treated as censoring): **0.702**
- Backward-only ($z=0$ survivors only) $1 - S_{\mathrm{KM}}(5\,\mathrm{Gyr})$: **0.622**
- **Survivor bias ($P_{\mathrm{surv-only}} - \mathrm{CIF}_{\mathrm{quench}}$)**: **-0.034**

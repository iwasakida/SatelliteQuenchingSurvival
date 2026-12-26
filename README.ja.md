# SatelliteQuenchingSurvival

**生存時間解析と競合リスクによる衛星銀河クエンチング・ハザード関数の推定と投影位相空間の復元限界**

[English](README.md) | **日本語 (Japanese)**

> **論文へのクイックアクセス:** [**論文 PDF を開く (`paper/manuscript.pdf`)**](paper/manuscript.pdf) · [LaTeX 原稿 (`paper/manuscript.tex`)](paper/manuscript.tex) · [図表一覧 (`paper/README.md`)](paper/README.md) · [参考文献 BibTeX (`paper/references.bib`)](paper/references.bib)

![親ハロー質量別・落下時恒星質量別の星形成生存曲線（Kaplan-Meier）と瞬間クエンチング・ハザード関数](figures/fig02_hazard_and_survival.png)

---

## 使用データ

- **IllustrisTNG TNG100-1 衛星銀河コホート**：1,277 FoF 群に属する $z=0$ 衛星銀河 **7,826 天体**（$\log_{10}(M_\star/M_\odot) \ge 9.0$、親ハロー $\log_{10}(M_{200,\mathrm{crit}}/M_\odot) \ge 12.0$）を SubLink 主系列で遡及追跡。落下時既停止の pre-quenched 973 銀河（12.4%）を分離し、落下時星形成の **6,853 銀河**をリスク集合として解析（落下後クエンチング 3,191 件、$z=0$ 右打ち切り 3,662 件）。
- **FoF 群層化リーク防止分割**：親ハロー $M_{200}$ 帯で層化し、同一ハロー内のリークを遮断した 60/20/20 分割（学習 766 群・4,068 at-risk / 検証 256 群・1,414 at-risk / 独立テスト 255 群・1,371 at-risk）。
- **外部・実観測検証データ**：
  - **DESI DR1 BGS Group Catalog**：低赤方偏移（$0.01 \le z \le 0.10$）実観測衛星 **32,163 天体**。
  - **TNG300-1 大体積ゼロショット検証**：20.5 倍体積の未知 **385 FoF 群**（25 銀河団含む、**1,550** at-risk 衛星）。
  - **$z=0.5 \to 0$ 前方追跡コホート**：生存バイアス定量化のための星形成衛星 **1,974 天体**。

## 手法

- **ノンパラメトリック・ハザードと競合リスク推定**：Kaplan–Meier 生存関数 $S(t)$、境界反射補正付きガウスカーネル平滑化ハザード $h(t)$（$\sigma_t = 0.6\,$Gyr）、および Aalen–Johansen 累積発生関数（CIF）により、非合体の環境主導クエンチング（$k=1$）と合体随伴クエンチング（$k=2$, $\pm 0.5\,$Gyr）・前方破壊/合流（$k=3$）を分解。
- **非比例・非線形生存モデル**：`Baseline-Exp`、`Weibull-AFT`、`LogNormal-AFT`、`Cox-PH`（Schoenfeld 残差検定付き）、`RSF`、`GBSA`、および時間と物理量の非線形交互作用を許す離散時間勾配ブースティングハザード **`Discrete-Hazard-HGB`**（$0.5\,$Gyr 幅・$K=20$ ビン）を同一分割で比較。
- **3D→投影位相空間（PPS）の情報劣化評価**：入れ子特徴量 **F1**（3D＋落下時物理 10 特徴）、**F2**（$z=0$ 3D 位相空間 4 特徴）、**F3**（観測可能な投影位相空間 $(R_{\mathrm{proj}}/R_{200}, |\Delta v_{\mathrm{los}}|/\sigma)$ 4 特徴）を Uno's IPCW C-index・IBS・動的 $\mathrm{AUC}(t)$・5 分位較正・500 回 FoF クラスターブートストラップで評価。

## 主な成果

![TNG100-1 と DESI DR1 BGS 実観測における動径距離×親ハロー質量別の衛星静穏率プロファイル比較](figures/fig05_desi_vs_tng_pps.png)

- **遅延→急上昇型ハザード関数の頑健性**：6,853 at-risk 衛星の瞬間ハザードは $h(0.3\,\mathrm{Gyr}) = 0.062\,\mathrm{Gyr}^{-1}$ から $0.227\,\mathrm{Gyr}^{-1}$ へ **3.66 倍**上昇（高ガス比衛星では **14.0 倍**）。全 8 通りの定義感度分析でも **1.81〜7.71 倍**の上昇形状が維持。
- **環境主導が 98.2% を占める**：落下後クエンチング 3,191 件のうち、非合体環境主導（$k=1$）が **98.2%**（3,134 件）、合体随伴（$k=2$）は **1.8%**（57 件）。
- **非比例 ML モデルの優位と高較正**：Cox 比例ハザード仮定は 4/10 共変量で棄却（$p < 0.05$）。独立テストで `Discrete-Hazard-HGB` が Uno's IPCW C-index **0.836** $[0.780, 0.855]$・IBS **0.0968**・平均動的 AUC **0.928**・5 分位較正誤差 **2.1% 未満**（$t=1$–$6\,$Gyr）を達成（Cox-PH **0.811**、定数ハザード **0.500**）。
- **ボトルネックは 2D 射影ではなく落下時ガス比**：F1（0.836）から $z=0$ 3D の F2（0.802）で $-0.034$ 低下（主因は未観測 $f_{\mathrm{gas,infall}}$, $\Delta C = 0.117$）する一方、3D→PPS 幾何射影（F3: **0.800**, $z=0$ 静穏 AUROC **0.863**）による追加劣化は **$-0.002$** と極小。
- **DESI DR1・TNG300-1・生存バイアス検証**：$R_{\mathrm{proj}}/R_{200} < 1$ で DESI と TNG100-1 は **Pearson $r = 0.942$** と強く一致（$R > R_{200}$ の群ファインダー色バイアスも同定）。TNG300-1 ゼロショット評価は F1 **0.831** $[0.817, 0.845]$（Cox-PH 0.791）・F3 **0.783**、$z=0.5 \to 0$ 前方追跡（$\mathrm{CIF}_{\mathrm{disrupt}} = 0.074$）による後方生存バイアスは **$-3.4$ ポイント**（0.622 vs 0.656）と軽微。

## リポジトリ構成と再現手順

| パス | 内容 |
| --- | --- |
| [`paper/`](paper/) | 論文 PDF（`manuscript.pdf`）、LaTeX 原稿（`manuscript.tex`）、`references.bib`、`README.md` |
| [`scripts/`](scripts/) | TNG100-1/TNG300-1/前方コホート取得、生存・競合リスク解析、DESI 検証、作図、論文数値自動照合（`01_`〜`17_`） |
| [`figures/`](figures/)・[`tests/`](tests/) | 論文図（PDF/PNG, Figs. 1–7）および単体テスト（`tests/test_survival_labels.py`） |

```sh
uv sync --locked --python 3.12
uv run --locked pytest tests/test_survival_labels.py -v
# 生データ取得（scripts/01_, 04_, 15_, 16_, 17_）には .env.tng に TNG_API_KEY を設定
uv run --locked python scripts/03_build_survival_table.py
uv run --locked python scripts/05_make_splits.py
uv run --locked python scripts/06_nonparametric_hazard.py --split all
uv run --locked python scripts/07_train_survival_models.py --n-boot 500
uv run --locked python scripts/08_projected_phase_space.py --eval-split test --n-boot 500
uv run --locked python scripts/10_make_figures.py
uv run --locked python scripts/14_verify_manuscript.py
```

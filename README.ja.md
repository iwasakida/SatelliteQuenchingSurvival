# Satellite Quenching Survival（衛星銀河クエンチングの生存時間解析）

[English](README.md) | [日本語 (Japanese)](README.ja.md)

> **論文へのクイックアクセス：** [**論文 PDF を開く (`paper/manuscript.pdf`)**](paper/manuscript.pdf) · [**LaTeX 原稿 (`paper/manuscript.tex`)**](paper/manuscript.tex) · [**論文・図表一覧 (`paper/README.md`)**](paper/README.md) · [**参考文献 BibTeX (`paper/references.bib`)**](paper/references.bib)

銀河群・銀河団へ落下した衛星銀河が星形成を停止（クエンチング）するまでの**瞬間停止率（ハザード関数）**を、IllustrisTNG（TNG100-1・TNG300-1）の生存時間解析および競合リスク解析によって推定し、観測可能な投影位相空間からの復元限界と DESI DR1 BGS Group Catalog との整合性を検証した研究リポジトリです。

## 主な研究成果

- **遅延→急上昇型ハザード関数の頑健性**：TNG100-1 の落下時星形成衛星 6,853 銀河（落下時既停止の pre-quenched 973 銀河・12.4% を分離）において、瞬間ハザードは初期 $h(0.3\,\mathrm{Gyr}) = 0.062\,\mathrm{Gyr}^{-1}$ からピーク $0.227\,\mathrm{Gyr}^{-1}$ へ **3.66 倍上昇**（高ガス比衛星では **14.0 倍**）。閾値・アパーチャ・落下定義・snapshot $\pm 1$ ずらしの全 8 通りの感度分析でも **1.81〜7.71 倍** の上昇形状が頑健に保たれました。
- **競合リスク分解（環境 vs 合体）**：落下後のクエンチングイベント（3,191 件）のうち、**98.2%（3,134 件）が非合体の環境主導（$k=1$）** であり、停止前後 $\pm 0.5\,\mathrm{Gyr}$ 以内に Major/Minor 合体を伴うもの（$k=2$）は **1.8%（57 件）** にとどまりました。
- **非比例・非線形生存モデルの優位性と高較正**：Cox 比例ハザード仮定は Schoenfeld 検定で 4/10 共変量が棄却（$p < 0.05$）。未知の FoF 群層化テスト分割（255 群・1,371 at-risk 衛星）において、離散時間勾配ブースティングハザードモデル（`Discrete-Hazard-HGB`）が Uno's IPCW C-index **0.836** [0.780, 0.855]・IBS **0.0968**・平均動的 AUC **0.928**・5 分位較正誤差 **2.1% 未満**（$t = 1$〜$6\,\mathrm{Gyr}$）を達成し、Cox-PH（0.811）や定数ハザード基準（0.500）を大きく上回りました。
- **投影位相空間（PPS）への射影ボトルネック**：3D 真値＋落下時物理量（F1: 0.836）から $z=0$ 3D 座標（F2: 0.802）への制限で C-index は $-0.034$ 低下する（主因は未観測の落下時ガス比 $f_{\mathrm{gas,infall}}$, $\Delta C = 0.117$）一方、3D から観測可能な投影位相空間 $(R_{\mathrm{proj}}/R_{200}, |\Delta v_{\mathrm{los}}|/\sigma)$ への幾何射影（F3: 0.800, $z=0$ 静穏分類 AUROC 0.863）による追加劣化は **$-0.002$** と極めて小さいことを示しました。
- **DESI DR1 BGS 実観測照合**：低赤方偏移（$0.01 \le z \le 0.10$）32,163 衛星との比較で、ビリアル半径内（$R_{\mathrm{proj}}/R_{200} < 1$）の動径×ハロー質量静穏率プロファイルは **Pearson $r = 0.942$** と強く一致しました。一方、$R > R_{200}$ および高速度翼（$|\Delta v_{\mathrm{los}}|/\sigma > 1$）では DESI 群ファインダーの色依存メンバーシップ事前分布による観測選択バイアスを同定しました。
- **TNG300-1 大体積ゼロショット外部検証**：20.5 倍の体積をもつ TNG300-1 の未知 385 FoF 群（25 独立銀河団含む、1,550 at-risk 衛星）に対する再学習なしの評価で、`Discrete-Hazard-HGB` が F1 **0.831** [0.817, 0.845]（Cox-PH 0.791 [0.775, 0.807] を 95% 信頼区間非重複で有意上回り）、F3 **0.783** を達成しました。
- **$z=0.5 \to 0$ 前方追跡による生存バイアス定量化**：$z=0.5$ 星形成衛星 1,974 銀河を $z=0$ まで前方追跡し、中心合流・潮汐破壊を第 3 の競合リスク（$k=3$, $\mathrm{CIF}_{\mathrm{disrupt}}(5\,\mathrm{Gyr}) = 0.074$）として評価した結果、$z=0$ 生存者のみの後方追跡による累積クエンチング率の生存バイアスは **$-3.4$ ポイント**（$0.622$ vs $0.656$）と軽微であることを実証しました。

## 論文・ドキュメント・図表

- **論文**：[LaTeX 原稿 (`paper/manuscript.tex`)](paper/manuscript.tex) · [BibTeX (`paper/references.bib`)](paper/references.bib) · [論文・図表ガイド (`paper/README.md`)](paper/README.md)
- **研究設計・記録**：[研究計画・引き継ぎ仕様 (`RESEARCH_PLAN.md`)](RESEARCH_PLAN.md) · [進捗ログ (`PROGRESS.txt`)](PROGRESS.txt)
- **図表（PDF）**：[Fig 1 標本と前処理](figures/fig01_sample_and_prequenched.pdf) · [Fig 2 生存曲線とハザード関数](figures/fig02_hazard_and_survival.pdf) · [Fig 3 競合リスク CIF](figures/fig03_competing_risks_cif.pdf) · [Fig 4 モデル比較と PPS 劣化](figures/fig04_model_and_pps_comparison.pdf) · [Fig 5 較正・特徴量重要度・条件付きハザード](figures/fig06_calibration_and_importance.pdf) · [Fig 6 DESI DR1 BGS 実観測照合](figures/fig05_desi_vs_tng_pps.pdf) · [Fig 7 TNG300 外部検証と生存バイアス](figures/fig07_tng300_and_survivor_bias.pdf)

## 再現手順

```sh
uv sync --locked --python 3.12
uv run --locked pytest tests/test_survival_labels.py -v

# 1. IllustrisTNG データ取得（.env.tng に TNG_API_KEY を設定）
uv run --locked --env-file .env.tng python scripts/01_inventory.py --fetch
uv run --locked --env-file .env.tng python scripts/04_fetch_full_mpb.py --workers 12

# 2. 生存時間解析・モデル比較・投影位相空間実験・深掘り診断
uv run --locked python scripts/03_build_survival_table.py
uv run --locked python scripts/05_make_splits.py
uv run --locked python scripts/06_nonparametric_hazard.py --split all
uv run --locked python scripts/07_train_survival_models.py --n-boot 500
uv run --locked python scripts/08_projected_phase_space.py --eval-split test --n-boot 500
uv run --locked python scripts/12_deep_diagnostics.py

# 3. 外部検証（TNG300-1）・前方追跡（z=0.5）・DESI BGS 実観測照合
uv run --locked --env-file .env.tng python scripts/15_tng300_inventory.py --fetch
uv run --locked --env-file .env.tng python scripts/16_tng300_mpb_and_eval.py --fetch --workers 12
uv run --locked --env-file .env.tng python scripts/17_z05_forward_cohort.py --fetch --workers 12
uv run --locked python scripts/09_desi_validation.py
uv run --locked python scripts/13_desi_pps_audit.py

# 4. 全図の再生成と論文数値の自動照合
uv run --locked python scripts/10_make_figures.py
uv run --locked python scripts/14_verify_manuscript.py
```

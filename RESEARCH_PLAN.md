# 衛星銀河の環境クエンチング・ハザード関数推定
## Estimating the Quenching Hazard Function of Satellite Galaxies via Survival Analysis & Competing Risks

- **テーマ番号**：33（`銀河と機械学習_研究アイデア.txt` 参照、VAE 独立）
- **作成日**：2026-12-25（JST）
- **状態**：研究計画確定・実装未着手（データ取得・解析・精度検証は未実施）
- **作業フォルダー**：`/Users/daiki/Desktop/研究/SatelliteQuenchingSurvival/`
- **読むタイミング**：別の AI が初めて引き継ぐとき、大規模データ取得の前、モデル設計凍結・テスト開封の前、論文化の前

---

## 01　次の AI への引き継ぎ原則

1. **この文書と `PROGRESS.txt` だけを前提に段階的に進める。** 過去のチャット記憶や一時ファイルに依存しない。
2. **最初の作業は Phase 0〜1（環境確認・既存資産照合・小規模パイロット取得）** とし、いきなり全衛星の系譜データを取得しない。
3. **TNG100-1 の全 SubLink ファイル（442.5 GB）は絶対に一括ダウンロードしない。** 対象衛星の個別 Main Progenitor Branch（`sublink/mpb.hdf5`）と Group Catalog の単一フィールド取得で軽量に進める。
4. **データ保管ルール（`../データ保管/README.md`）を厳守する。** 既存プロジェクト（`GalaxyMergerMemory`、`GalaxyPhysicalTaxonomy` 等）のファイルは改変・削除せず、読み取り参照のみ行う。
5. **未実測の仮定を実測結果と混同しない。** 件数・容量・所要時間・評価指標は必ず実測後に `PROGRESS.txt` と `results/` に記録する。
6. **Held-out Test 分割は設定凍結まで絶対に開封しない。** Test を見てハイパーパラメータや定義を再調整した場合は「探索結果」として隔離し、最終評価と混ぜない。

---

## 02　科学的な問い・仮説・先行研究との差分

### 主問
銀河群・銀河団に落下した衛星銀河が星形成を停止（クエンチング）するまでの「生存時間」（落下からの経過時間 $T = t_{\text{quench}} - t_{\text{infall}}$）について、瞬間停止率である**ハザード関数 $h(t \mid \mathbf{x})$** は、落下時の恒星質量・ガス比・宿主ハロー質量・軌道によってどのように変化するか。また、観測可能な**投影位相空間** $(R/R_{200}, |\Delta v|/\sigma_v)$ のみから、クエンチング確率と残留星形成寿命をどこまで復元できるか。

### 4 つの具体的な副問（Q1〜Q4）
- **Q1（ハザード関数の形状）**：衛星銀河のクエンチングは、一般に唱えられる「遅延の後に急停止（delayed-then-rapid）」に相当する立ち上がり型／単一ピーク型のハザード関数で表されるか。それとも、恒星質量・宿主ハロー質量・ガス比によって形状（即座減少・平坦・遅延後急上昇・二峰性）が質的に異なるか。
- **Q2（右側打ち切りを含む非線形生存予測）**：現在 $z=0$ で未停止の衛星（右側打ち切り）を厳密に扱ったとき、非線形・非比例ハザードの生存モデル（Random Survival Forests / Gradient Boosted Survival / 離散時間ハザードモデル）は、単純な定数遅延モデルや Cox 比例ハザードモデルを FoF 群独立検証で有意に上回るか。
- **Q3（競合リスク：Competing Risks）**：星形成停止を「環境主導の停止（剥離・枯渇）」と「合体随伴の停止（停止近傍で Major/Minor 合体を経験）」の競合リスクに分解したとき、原因別ハザード関数（Cause-Specific Hazard）および累積発生関数（CIF）は質量・ハロー質量ごとにどう異なるか。
- **Q4（投影位相空間への射影と復元限界）**：真の 3 次元軌道・落下時物理量ではなく、観測可能な投影位相空間 $(R/R_{200}, |\Delta v|/\sigma_v)$ と $z=0$ の観測量（$M_\star, M_{200}$）のみを入力としたとき、生存予測性能（C-index・Integrated Brier Score）はどれだけ低下するか。また、その予測分布は実観測（DESI DR1 BGS Group Catalog）の衛星静穏率分布と整合するか。

### 先行研究と本研究の位置づけ
- **既報の主要知見**：
  - Wetzel et al. (2013)：SDSS と N 体シミュレーションを組み合わせた「遅延→急停止（delayed-then-rapid）」の 2 段階パラメータ化モデル。
  - Oman & Hudson (2016)、Rhee et al. (2017)：投影位相空間上の領域と落下時刻分布の統計的対応づけ。
  - Donnari et al. (2020, 2021)、Joshi et al. (2020)：IllustrisTNG（TNG100/TNG300）における衛星静穏率の質量・ハロー質量・落下時刻依存性。
  - Masson & Parker (2026)：IllustrisTNG を用いた投影位相空間からの落下時刻較正。
  - HI 非検出に対する左側打ち切り生存解析（Kaplan-Meier / Cox）や、衛星クエンチングへの Kaplan-Meier の適用例。
- **本研究の独自性候補（Phase 0 の文献照合で最終確定）**：
  1. 静穏率の静的集計や平均遅延時間の点推定ではなく、右側打ち切りを統一的に扱った**共変量条件付き瞬間ハザード関数 $h(t \mid \mathbf{x})$ の直接推定**（比例ハザード仮定の検証と非比例ハザードのモデル化）。
  2. 合体随伴 vs 環境主導を分離する**競合リスク解析（原因別ハザード＋累積発生関数 CIF）**の導入。
  3. 同一の FoF 群独立分割上で、**「真の 3D＋落下時物理量」→「$z=0$ 3D」→「投影位相空間のみ」の情報劣化幅**を定量化し、実観測群カタログでの整合範囲を明示する点。

### 物理的解釈の限界（あらかじめ明記すべき制約）
- 本研究の主標本は $z=0$（Snapshot 99）で現存する衛星銀河を過去に遡る**後ろ向きコホート**である。したがって、落下後に中心銀河へ合流・潮汐破壊されて $z=0$ に残っていない衛星（生存バイアス / survivor bias）は主解析に含まれない。この限界を明記し、可能であれば Phase 5 以降の副解析として $z=0.5$ または $z=1.0$ 落下コホートの前方追跡（「中心合流・破壊」を第 3 の競合リスクとする検証）でバイアス幅を確認する。
- IllustrisTNG のハザード関数は特定のサブグリッド物理（フィードバック・ガス剥離解像度）に基づくモデル出力であり、**そのまま実宇宙の真値とは主張しない**。

---

## 03　作業環境・ディレクトリ設計・既存資産

### ハードウェア・容量制約（2026-12-25 実測）
- 環境：macOS（Mac mini）、SSD 空き容量 **92 GiB**（`/dev/disk3s5`、総容量 228 GiB）、`uv` 利用可能（`/Users/daiki/.local/bin/uv`）。
- 容量ガードレール：
  - パイロット取得上限：**2 GB 以内**
  - 本解析の作業データ上限：**10 GB 以内**
  - SSD 空き容量下限：**常時 30 GiB 以上**（下回ったら新規取得を停止し、不要一時ファイルの整理または Drive 退避を行う）
- 並列度：他作業や常駐プロセスを圧迫しないよう、API 取得は礼儀正しいレート制御（同時 1〜2 接続）、重計算は CPU スレッド 2〜4 から開始。

### ディレクトリ構造（`SatelliteQuenchingSurvival/`）
```text
SatelliteQuenchingSurvival/
├── README.md                  # 入口・再現手順
├── RESEARCH_PLAN.md           # 本書（研究計画・引き継ぎ仕様）
├── PROGRESS.txt               # 毎回の進捗・実測・次の一手
├── .gitignore                 # .env.tng, data/raw/, .venv/ 等を除外
├── pyproject.toml / uv.lock   # uv 固定環境
├── configs/
│   ├── pilot.yaml             # パイロット設定（標本条件・乱数種・容量上限）
│   └── main.yaml              # 本解析凍結設定（Phase 4 完了後に確定）
├── data/
│   ├── manifest.csv           # 出典・URL・取得日・サイズ・SHA-256・利用条件
│   ├── raw/                   # 原データ（TNG 単一フィールド HDF5、MPB HDF5 等）
│   └── derived/               # 生存解析表、競合リスク表、FoF 分割表、投影位相空間表
├── scripts/                   # 00〜12 の段階的スクリプト
├── tests/                     # ラベル・打ち切り・分割・投影のユニットテスト
├── results/                   # 監査記録、標本フロー、評価表、感度分析結果
└── figures/                   # 論文品質図（PDF + PNG、`../科学論文の図作成ガイド.md` 準拠）
```

### Python 環境（`uv` で構築）
- 必須パッケージ：`numpy`, `pandas`, `pyarrow`, `h5py`, `astropy`, `scipy`, `scikit-learn`, `lifelines`, `scikit-survival`, `matplotlib`, `requests`, `pyyaml`, `pytest`
- 任意（Phase 4 で離散時間ハザードの非線形比較に使用）：`lightgbm` または `xgboost`（Apple Silicon での動作を Phase 0 で確認）

### 既存ローカル資産と保管台帳（確認済み）
- **TNG API 認証**：`../GalaxyMergerMemory/.env.tng` がローカルに存在（値はチャット出力・Git 記録禁止）。本プロジェクトでも同形式のローカル `.env.tng`（`.gitignore` 対象）または環境変数 `TNG_API_KEY` を利用する。
- **TNG100-1 時刻表**：`../GalaxyMergerMemory/data/raw/snapshots_api.json` に全 100 snapshot のメタデータが保存済み。
- **Drive 保管台帳の既存 TNG ファイル**（`python3 ../データ保管/復元.py` で確認済み）：
  - `GalaxyMergerMemory--simulation--0001.zip`：`GroupFirstSub.hdf5`, `SubhaloFlag.hdf5`, `SubhaloGrNr.hdf5`, `SubhaloMassType.hdf5`（TNG100-1, snap 99）
  - `GalaxyMergerMemory--simulation--0002.zip`：`merger_history.99.hdf5`（TNG100-1, snap 99）
  - ※ 必要に応じて上記を復元参照するか、本プロジェクト `data/raw/` に独立取得し `data/manifest.csv` に SHA-256 を記録する（既存プロジェクト配下は書き換えない）。
- **実観測群カタログ（ローカル存在確認済み）**：
  - `../GalaxyPhysicalTaxonomy/data/raw/bgs-groups-dr1-v1.0.fits`（289.9 MB、Drive 台帳 `GalaxyPhysicalTaxonomy--catalog--0001.zip` にも保管済み）。

---

## 04　データ取得設計

### 4.1 IllustrisTNG（TNG100-1）
宇宙論パラメータ（Planck 2015、公式仕様より）：$h = 0.6774$, $\Omega_m = 0.3089$, $\Omega_\Lambda = 0.6911$, $\Omega_b = 0.0486$, 箱サイズ $L_{\text{box}} = 75,000\text{ ckpc}/h$。

1. **Snapshot 99（$z=0$）Group Catalog 単一フィールド取得**
   - Web API から必要列のみ個別取得（各数 MB〜数十 MB 規模）：
     - Group 列：`GroupFirstSub`, `Group_M_Crit200`, `Group_R_Crit200`, `GroupPos`, `GroupVel`, `GroupNsubs`
     - Subhalo 列：`SubhaloFlag`, `SubhaloGrNr`, `SubhaloMassType`, `SubhaloSFR`, `SubhaloSFRinRad`, `SubhaloPos`, `SubhaloVel`, `SubhaloHalfmassRadType`, `SubhaloBHMass`, `SubhaloBHMdot`（任意：AGN 交絡点検用）
   - 単位変換は公式仕様と HDF5 属性で必ず実確認する（例：質量 $10^{10} M_\odot/h \to M_\odot$、座標 $\text{ckpc}/h \to \text{pkpc}$、周期境界条件 $L_{\text{box}}$ の最短距離処理）。
2. **対象衛星の SubLink Main Progenitor Branch（MPB）取得**
   - エンドポイント：`/api/TNG100-1/snapshots/99/subhalos/{subfind_id}/sublink/mpb.hdf5`
   - 取得対象：Snapshot 99 の選択条件を満たす衛星銀河、および対応する宿主中心銀河（`GroupFirstSub`）の MPB。
   - まずは **Phase 1 パイロット（5〜10 FoF 群、計 100〜300 衛星）** で、`mpb.hdf5` 内の全キー・dtype・サイズ・1 銀河あたり取得時間を実測する。
   - 本取得（Phase 3）では、SQLite または JSONL の取得キューで中断・再開可能にし、HTML エラー混入・0 バイトファイル・HDF5 破損を自動検証する。
   - **重要確認項目（Phase 1 で実測）**：`mpb.hdf5` に `Group_M_Crit200`, `Group_R_Crit200`, `GroupPos`, `GroupVel`, `FirstSubhaloInFOFGroupID`, `SubhaloGrNr`, `SubhaloMassType`, `SubhaloSFR`, `SubhaloSFRinRad`, `SubhaloPos`, `SubhaloVel`, `SubhaloFlag`, `SubhaloID`, `MainLeafProgenitorID` が含まれるか確認し、不足列があれば宿主中心 MPB との結合または必要最小限の補助取得手順を確定する。
3. **合体履歴（競合リスク用）**
   - `merger_history.99.hdf5`（Rodriguez-Gomez et al. 2017 / Eisert et al. 2022）または `sublink/mpb.hdf5` と SubLink 枝情報の整合を確認し、停止時刻近傍での Major（$\mu > 1/4$）・Minor（$1/10 < \mu \le 1/4$）合体の有無を判定する。

### 4.2 実観測データ（Phase 6：整合性点検用）
- **DESI DR1 BGS Group Catalog**：`../GalaxyPhysicalTaxonomy/data/raw/bgs-groups-dr1-v1.0.fits` を読み取り専用で参照。群 ID、中心／衛星フラグ、ハロー質量推定値、$R_{200}$、視線速度差、赤方偏移の列定義を監査。
- **SFR・恒星質量**：DESI DR1 FastSpecFit（既存ローカル派生表の有無を Phase 0 で確認し、無ければ必要列のみ取得）と `TARGETID` で 1 対 1 照合。

---

## 05　標本・生存時間・打ち切り・競合リスクの厳密な定義

すべての定義は `configs/pilot.yaml`（のちに `configs/main.yaml`）に明文化し、コード内にマジックナンバーを散在させない。

### 5.1 $z=0$ 衛星標本の選択条件
- `SubhaloFlag == 1`（非宇宙論的破片を除外）
- 衛星条件：`SubfindID != GroupFirstSub[SubhaloGrNr]`
- 宿主ハロー質量：$\log_{10}(M_{200,\text{crit}}/M_\odot) \ge 12.0$（群〜銀河団）
  - 層別ビン：$[12.0, 13.0)$（小群）、$[13.0, 14.0)$（大群）、$[14.0, \infty)$（銀河団）
- 恒星質量：主標本 $\log_{10}(M_{\star,\text{tot}}/M_\odot) \ge 9.0$（$2 R_{1/2,\star}$ 内質量または全束縛質量を統一、解像度確認のため $M_\star \ge 10^{9.5} M_\odot$ での感度分析を併記）
- 標本フロー表（`results/sample_flow.csv`）に、各条件通過後の「衛星数・固有 FoF 群数・除外理由」を保存する。

### 5.2 落下時刻 $t_{\text{infall}}$ の定義（起点 $t = 0$）
TNG の全 snapshot のスケール因子 $a$ から `astropy.cosmology.FlatLambdaCDM(H0=67.74, Om0=0.3089)` で宇宙年齢 $t_{\text{univ}}(\text{snap})$（単位：Gyr）を算出する。
- **主定義（$t_{\text{infall,host}}$）**：MPB を過去から $z=0$ に向かってたどり、現在の宿主中心銀河の MPB と同一の FoF 群（または 3 次元周期距離 $r_{3\text{D}} < R_{200,\text{host}}$）に**初めて入った snapshot** の宇宙年齢。
  - ※ 現在の宿主中心と同一 FoF に入る条件と $r_{3\text{D}} < R_{200}$ 通過条件の差を Phase 1〜2 で監査し、欠損・スプラッシュバック（再脱出・再落下）件数を集計する。
- **感度分析用の別定義**：
  1. `infall_any_sat`：現在の宿主か否かを問わず、初めて任意の $M_{200} \ge 10^{12} M_\odot$ ハローの衛星になった時刻（群内前処理を含む総衛星時間）。
  2. `infall_last`：スプラッシュバック後に最後に $R_{200}$ を横切った時刻。
  3. Snapshot 離散化誤差：隣接 snapshot へ $\pm 1$ ずらした感度分析。

### 5.3 前処理済み銀河（Pre-quenched）の分離
- 落下時点 $t_{\text{infall}}$（または落下直前の基準 snapshot）で**既に静穏（quenched）であった衛星**は、落下後の生存時間が定義できない（$T \le 0$、左側打ち切り／初期イベント済み）。
- これらを $T = 0$ として生存曲線に混ぜず、**`pre_quenched` コホートとして明確に分離**し、恒星質量・宿主質量別の前処理率（pre-quenched fraction）として別途報告する。
- 主たる生存時間解析の対象（リスク集合：at-risk cohort）は、**落下時点で星形成中であった衛星銀河**に限定する。

### 5.4 星形成停止時刻 $t_{\text{quench}}$ と右側打ち切り
- **sSFR の計算**：$\text{sSFR} = \text{SFR} / M_\star$（$\text{SFR} = 0$ の場合は対数計算前に下限クリップ、例：$\log_{10}\text{sSFR} = -13.0$ かつゼロフラグを保持）。主定義は `SubhaloSFRinRad` / `SubhaloMassInRadType[:,4]`（$2 R_{1/2,\star}$ 内、観測アパーチャに近く解像度雑音も少ない）とし、全束縛値（`SubhaloSFR` / `SubhaloMassType[:,4]`）を感度分析に回す。
- **主定義（停止時刻）**：$t > t_{\text{infall}}$ において初めて $\log_{10}(\text{sSFR}/\text{yr}^{-1}) < -11.0$ となり、その後 $z=0$ まで星形成主系列へ恒常的に復帰しない（例：連続 2 snapshot 以上静穏、かつ $z=0$ でも静穏）最初の snapshot の宇宙年齢。
- **感度分析**：
  - 固定閾値：$\log_{10}\text{sSFR} < -10.5, -11.0, -11.5\text{ yr}^{-1}$
  - 赤方偏移依存の主系列基準：各 snapshot の中心銀河星形成主系列（SFMS）からの乖離 $\Delta \log\text{sSFR} < -1.0\text{ dex}$
  - 一過性低下後に若返り（rejuvenation）した衛星の件数と除外感度。
- **生存時間 $T_i$ と打ち切り指示変数 $\delta_i$**：
  - $\delta_i = 1$（イベント発生）：$T_i = t_{\text{quench},i} - t_{\text{infall},i} > 0$
  - $\delta_i = 0$（右側打ち切り：$z=0$ 時点で星形成継続）：$T_i = t(z=0) - t_{\text{infall},i} > 0$

### 5.5 競合リスク（Competing Risks）のイベント分類
主解析のイベント（$\delta_i = 1$）を、物理的経路の候補により次の排他的な原因 $k \in \{0, 1, 2\}$ に分解する：
- **$k = 0$**：右側打ち切り（$z=0$ で未停止）
- **$k = 1$**：環境主導の停止（$t_{\text{quench}}$ 前後 $\pm \Delta t_{\text{merge}}$、主設定 $\pm 0.5\text{ Gyr}$ 以内に Major/Minor 合体記録なし）
- **$k = 2$**：合体随伴の停止（$t_{\text{quench}}$ 前後 $\pm \Delta t_{\text{merge}}$ 以内に Major または Minor 合体あり；窓幅 $\pm 0.25, \pm 0.5, \pm 1.0\text{ Gyr}$ で感度分析）
- ※ 注意：「合体随伴」は時間的近接に基づく操作上の定義であり、合体による直接因果（AGN 誘発等）を単独で断定しない。ガス枯渇率・BH 降着率の変化を補助指標として併記する。

---

## 06　データ分割とリーク防止

- **分割単位**：**FoF 群 ID（`SubhaloGrNr` at $z=0$）**。同じ群・銀河団に属する衛星は必ず同一分割に入れる（衛星単位のランダム分割は禁止）。
- **層化**：宿主ハロー質量 $M_{200}$ ビン（小群／大群／銀河団）と衛星数ビンで層化。
- **比率**：Train 60% / Validation 20% / Held-out Test 20%。
- **保存先**：`data/derived/split_assignment.parquet`（`subfind_id`, `fof_id`, `split`, `stratum`）。
- **テスト保護規則**：Phase 5 でモデル・特徴量・ハイパーパラメータを `configs/main.yaml` に凍結するまで、`split == "test"` の行は一切読み込まない（スクリプト側でデフォルト除外するガードを実装）。

---

## 07　解析・モデリング・評価設計

### 7.1 ノンパラメトリック推定とハザード形状の可視化（Phase 4A）
- Kaplan-Meier 生存関数 $\hat{S}(t)$ と 95% 信頼帯（群単位ブートストラップ）。
- Nelson-Aalen 累積ハザード $\hat{H}(t)$ とカーネル平滑化（Epanechnikov / Gaussian、バンド幅感度確認）による瞬間ハザード関数 $\hat{h}(t)$。
- 層別軸：落下時恒星質量 $M_{\star,\text{infall}}$、宿主ハロー質量 $M_{200,\text{infall}}$、落下時ガス比 $f_{\text{gas,infall}} = M_{\text{gas}}/(M_{\text{gas}}+M_\star)$、初回近心点距離 $r_{\text{peri}}/R_{200}$。
- 競合リスク：Aalen-Johansen 推定量による原因別累積発生関数 $\text{CIF}_1(t), \text{CIF}_2(t)$。

### 7.2 生存解析モデルの比較（Phase 4B：3D 真値＋落下時特徴量）
入力特徴量セット **F1（理論上限：真の 3D＋落下時）**：
- $\log_{10} M_{\star,\text{infall}}$、$\log_{10} M_{200,\text{infall}}$、$\log_{10}(M_{\star,\text{infall}}/M_{200,\text{infall}})$、$f_{\text{gas,infall}}$、$\log_{10}\text{sSFR}_{\text{infall}}$、$z_{\text{infall}}$、軌道特徴（落下時の動径・接線速度比 $v_r/V_{200}, v_t/V_{200}$、または近心点通過の有無）。
  - ※ リーク注意：落下後の未来情報（例：停止直前のガス量や $z=0$ の sSFR）は F1 に絶対に入れない！

比較モデル群（同一 Train/Val 分割）：
1. **Baseline-Exp**：定数ハザード（指数分布）モデル
2. **Baseline-DelayedExp**：Wetzel 型パラメトリックモデル（遅延時間 $t_{\text{delay}}$＋指数停止率 $\tau_{\text{fade}}$、または Weibull / Log-normal AFT）
3. **Cox-PH**：正則化 Cox 比例ハザードモデル（Schoenfeld 残差で比例ハザード仮定の破れを検定）
4. **RSF / GBSA**：Random Survival Forests および Gradient Boosted Survival Analysis（`scikit-survival`）
5. **Discrete-Time Hazard**：時間軸を離散ビン（例：0.25 Gyr または 0.5 Gyr）に展開した person-period 形式での離散ハザードモデル（時間×共変量の非線形交互作用により、比例ハザード仮定なしで「遅延→急上昇」のハザード形状 $h(t_j \mid \mathbf{x})$ を直接出力可能）
6. **競合リスクモデル**：Cause-Specific Cox / RSF、および Fine-Gray 部分分布ハザードモデル。

### 7.3 観測可能空間への射影実験（Phase 5）
TNG100-1 の各 FoF 群を直交 3 軸（$x, y, z$）およびランダム視線方向で投影し、周期境界を考慮した投影距離 $R_{\text{proj}}/R_{200}$ と視線速度差 $|\Delta v_{\text{los}}|/\sigma_{v,\text{los}}$（ハッブル流 $H(z)\Delta d_{\text{los}}$ を含む）を生成する。

特徴量セットの段階比較（すべて同じ FoF 分割）：
- **F1**：真の 3D＋落下時物理量（理論上限）
- **F2**：$z=0$ の 3D 位置・速度（$r_{3\text{D}}/R_{200}, |v_{3\text{D}}|/V_{200}$）＋ $z=0$ の $M_\star, M_{200}$
- **F3（実観測相当）**：投影位相空間 $(R_{\text{proj}}/R_{200}, |\Delta v_{\text{los}}|/\sigma_v)$ ＋ $z=0$ の $M_\star, M_{200}$ のみ
  - 視線投影の 3 軸は**同じ FoF 群に属する複数ビュー**として扱い、Train と Val/Test に同一群の別投影が混入しないようにする。
  - 実観測では真の $t_{\text{infall}}$ が未知であるため、F3 では **(a) 投影位相空間から現在静穏である確率 $P(\text{quenched} \mid \text{PPS})$**、および **(b) 生存モデルから周辺化した残留星形成寿命／落下後経過時間の事後予測精度** の両面を評価する。

### 7.4 評価指標と不確かさ
- **判別性能**：Uno's IPCW C-index（右側打ち切りに対して不偏）、時刻別動的 AUC $\text{AUC}(t)$（$t = 1, 2, 4, 6\text{ Gyr}$）。
- **確率較正・総合誤差**：Integrated Brier Score（IBS）、時刻別 Brier Score $BS(t)$、較正曲線（予測生存率 vs KM 実測生存率の傾き・切片）。
- **競合リスク評価**：原因別 IPCW C-index および原因別 Brier Score。
- **不確かさ**：すべての指標・モデル間差について、**FoF 群単位のクラスター・ブートストラップ（1,000 回）** で 95% 信頼区間を算出する。

---

## 08　段階的実装計画と Go/No-Go ゲート

| Phase | 内容 | 主なスクリプト | 成果物 | Go/No-Go ゲート |
| --- | --- | --- | --- | --- |
| **0** | 環境構築（`uv`）・先行研究精密照合・既存資産（TNG/DESI）確認 | `scripts/00_env_check.py` | `results/literature.md`, `results/env_check.txt` | 必要パッケージ動作確認、先行研究との差分整理完了 |
| **1** | TNG100-1 Snap 99 単一フィールド取得＋小規模パイロット MPB 取得（5〜10 FoF 群、100〜300 衛星） | `scripts/01_inventory.py`, `scripts/02_pilot_mpb.py` | `data/manifest.csv`, `results/inventory.txt`, `results/pilot_mpb_audit.md` | **ゲート1**：HDF5 キー・単位・ID 結合・容量見積もり・API 速度を確認。空き容量 $\ge 30\text{ GiB}$ |
| **2** | 生存時間・打ち切り・pre-quenched・競合リスク生成＋境界値ユニットテスト | `scripts/03_build_survival_table.py`, `tests/test_survival_labels.py` | `results/pilot_survival_audit.md`, `tests/` 全通過 | **ゲート2**：pre-quenched 分離・境界値テスト全通過・sSFR/落下定義感度が把握できている |
| **3** | 全対象衛星＋宿主中心 MPB 取得＋FoF 群層化分割の固定 | `scripts/04_fetch_full_mpb.py`, `scripts/05_make_splits.py` | `data/derived/survival_table.parquet`, `data/derived/split_assignment.parquet`, `results/sample_flow.csv` | **ゲート3**：取得欠損率 $< 1\%$（欠損理由記録済み）、FoF リーク 0、空き容量 $\ge 30\text{ GiB}$ |
| **4** | ノンパラメトリックハザード推定＋生存モデル群比較＋競合リスク解析（Train/Val のみ） | `scripts/06_nonparametric_hazard.py`, `scripts/07_train_survival_models.py`, `scripts/08_competing_risks.py` | `results/val_model_comparison.csv`, `results/val_sensitivity.csv`, `results/val_competing_risks.csv` | **ゲート4（見切り判定）**：① 定義変更でハザード形状が崩壊しない、② 単純定数遅延モデルを Val の群ブートストラップで有意に上回る |
| **5** | 投影位相空間射影実験（Train/Val）→ 設定凍結（`configs/main.yaml`）→ **Test 開封・最終評価** | `scripts/09_projected_phase_space.py`, `scripts/10_evaluate_test.py` | `results/test_final_metrics.csv`, `results/pps_degradation.csv` | Test 開封後のハイパーパラメータ再調整禁止（行う場合は探索結果として隔離） |
| **6** | DESI DR1 BGS Group Catalog との整合性点検・論文図表作成・保管台帳更新 | `scripts/11_desi_validation.py`, `scripts/12_make_figures.py` | `results/desi_pps_comparison.md`, `figures/*.pdf`, 保管台帳更新 | `../科学論文の図作成ガイド.md` 準拠、確定データを `../データ保管/README.md` に従い保管 |

### 保留・見切り条件（ゲート 4 等で発動）
- 落下時刻や sSFR 閾値の定義を変えたときに、ハザード関数の定性的形状（遅延→急上昇の有無や質量依存の順序）が不安定に反転する場合。
- 非線形生存モデルや離散時間ハザードモデルが、単純な定数遅延モデルを FoF 群独立検証（95% 信頼区間）で上回らない場合。
- 上記に該当した場合は、無理に有意差を演出せず、**「単純遅延モデルで十分である範囲」または「定義依存性の限界」を明記して保留・方針転換**する。

---

## 09　ユニットテスト必須項目（`tests/test_survival_labels.py`）

合成系譜データを用いて、本解析前に以下の境界値をすべて自動テストする：
1. **通常イベント**：落下時星形成 → 途中から連続静穏 → $T = t_{\text{quench}} - t_{\text{infall}} > 0, \delta = 1$。
2. **右側打ち切り**：落下時星形成 → $z=0$ まで星形成継続 → $T = t(z=0) - t_{\text{infall}} > 0, \delta = 0$。
3. **前処理済み（pre-quenched）**：落下時点ですでに静穏 → 主生存解析コホートから除外され、`pre_quenched = True` に分類。
4. **一過性低下・若返り（rejuvenation）**：1 snapshot だけ閾値割れしてすぐ復帰したケースが誤って早期クエンチング扱いされないこと。
5. **スプラッシュバック**：$R_{200}$ を一度出て再突入した場合に、`infall_first` と `infall_last` が仕様通り区別されること。
6. **競合リスク窓判定**：$t_{\text{quench}}$ のちょうど窓境界（例：$\pm 0.5\text{ Gyr}$）に合体がある場合の分類一致。
7. **周期境界距離**：ボックス境界（0 と $75,000\text{ ckpc}/h$）をまたぐ衛星と宿主中心の 3D 距離・投影距離が正しく折り返されること。
8. **FoF 分割リーク検査**：Train / Val / Test 間で `fof_id` の共通集合が空集合であること。

---

## 10　図表計画（`../科学論文の図作成ガイド.md` 準拠）

最終成果物として以下をベクター PDF（＋確認用 PNG）で再生成可能にする：
1. `fig01_sample_and_prequenched.pdf`：標本フロー、$M_\star$–$M_{200}$ 分布、および質量・ハロー質量別の pre-quenched 率。
2. `fig02_hazard_and_survival.pdf`：質量・ハロー質量・ガス比で層別した Kaplan-Meier 生存曲線 $S(t)$ と平滑化ハザード関数 $h(t)$（遅延→急上昇の有無を直接可視化）。
3. `fig03_competing_risks_cif.pdf`：環境主導（$k=1$）vs 合体随伴（$k=2$）の累積発生関数（CIF）の比較。
4. `fig04_model_comparison_calibration.pdf`：モデル群（定数遅延・Cox・RSF・離散ハザード）の C-index / IBS（群ブートストラップ 95% CI）と較正曲線。
5. `fig05_pps_projection_degradation.pdf`：F1（3D 真値）→ F2（$z=0$ 3D）→ F3（投影位相空間）の予測性能劣化と、投影位相空間 $(R/R_{200}, |\Delta v|/\sigma_v)$ 上の予測クエンチング確率マップ。
6. `fig06_desi_comparison.pdf`：TNG100-1 模擬投影位相空間と DESI DR1 BGS Group Catalog 実観測の衛星静穏率分布の比較（選択範囲を統一）。

---

## 11　一次資料・参照先

- IllustrisTNG Data Specifications：https://www.tng-project.org/data/docs/specifications/
- IllustrisTNG Web API Documentation：https://www.tng-project.org/data/docs/api/
- IllustrisTNG TNG100-1 Downloads：https://www.tng-project.org/data/downloads/TNG100-1/
- DESI DR1 BGS Group Catalog：https://data.desi.lbl.gov/doc/releases/dr1/vac/bgs-groups/
- DESI DR1 FastSpecFit：https://data.desi.lbl.gov/doc/releases/dr1/vac/fastspecfit/
- Wetzel et al. (2013), MNRAS, 432, 336（遅延→急停止モデル）
- Oman & Hudson (2016), MNRAS, 463, 3083（投影位相空間とクエンチング時刻）
- Rhee et al. (2017), ApJ, 843, 128（投影位相空間の落下時刻領域）
- Donnari et al. (2021), MNRAS, 500, 4004（IllustrisTNG 衛星静穏率と前処理）
- ローカル共通ルール：`../データ保管/README.md`、`../科学論文の図作成ガイド.md`

---

## 12　作業終了時の `PROGRESS.txt` 記載テンプレート

別の AI が引き継げるよう、各セッション終了時に必ず `PROGRESS.txt` 末尾へ以下を追記する：

```text
=== YYYY-MM-DD (担当フェーズ: Phase X) ===
[完了した作業]
- ...
[実行コマンドと設定]
- ...
[入出力パスと件数]
- ...
[実測リソース]
- 取得容量: ... / SSD空き容量: ... GiB / 所要時間: ...
[検証結果・ゲート判定]
- ...
[判断と根拠]
- ...
[未解決点・注意点]
- ...
[次のAIが最初に実行すること]
1. ...
```

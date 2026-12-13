# Japanese Translation Glossary (`i18n`)

This glossary defines the canonical Japanese terminology for `optiseed`
documentation (`docs/locale/ja/`) and future GUI translations. All Japanese
translations must follow these terms for consistency.

## Style guidelines

- **Tone**: Use polite, clear technical Japanese (**です・ます調**).
- **Method names**: Keep algorithm and method names in English
  (`Sobol'`, `LHS`, `GFP`, `MaxPro`, `Best Candidate`, as well as their CLI/API
  identifiers `sobol`, `lhs`, `gfp`, `maxpro`, `best-candidate`).
- **Identifiers and schemas**: Never translate Python symbol names, CLI
  subcommands/flags, CSV/JSON column and key names (`n_samples`, `n_dim`,
  `n_existing`, `bounds`, `names`, `role`, `index`, `seed`, etc.), or library
  error messages.
- **API reference**: `docs/api.rst` and autosummary-generated API pages remain
  in English.
- **UI labels**: Until the GUI itself is localized, refer to English GUI
  labels accurately or pair them clearly with their Japanese equivalent when
  helpful; once GUI localization lands, match the localized GUI labels using
  this glossary.

## Core terminology

| English | Japanese | Notes |
| --- | --- | --- |
| design / initial design | 計画 / 初期計画（初期点集合） | Use 初期計画 or 計画 as the primary term for experimental design (`Design`). |
| point / points | 点 / 点集合 | Use 点 for individual samples and 点集合 for a set of points. |
| seed / effective seed | シード / 実効シード | Use シード for RNG seed and 実効シード for `design.seed` / `pool.seed`. |
| space-filling | 空間充填（スペースフィリング） | Primary term: 空間充填 (e.g. 空間充填計画, 空間充填性). |
| search space / space | 探索空間 / 空間 | Use 探索空間 for `Space`; 空間 when brief. |
| bounds / lower / upper | 範囲（境界） / 下限 / 上限 | Use 範囲 or 境界 for `bounds`, 下限 for `lower`, 上限 for `upper`. |
| dimension | 次元 | Use 次元 (and 次元名 for dimension names). |
| unit cube | 単位超立方体（`[0, 1]` 空間） | Primary term: 単位超立方体. |
| existing points | 既存点 | Points already evaluated or fixed prior to augmentation/selection. |
| candidate / candidate set / candidate pool | 候補点 / 候補集合 / 候補プール | Use 候補点 for candidates, 候補集合 for candidate set, 候補プール for candidate pool. |
| augment / augmentation | 追加配置（拡張） | Use 追加配置 for `augment` (adding new points to existing points). |
| select / selection | 選択 | Use 選択 for `select` (choosing a subset from candidates). |
| constraint / constrained region | 制約 / 制約領域 | Use 制約 for constraint, 制約付き計画 for constrained design. |
| feasible / feasible region | 実行可能 / 実行可能領域 | Use 実行可能候補点 for feasible candidates, 実行可能率 for feasible fraction. |
| method / strategy | 手法 | Use 手法 for sampling method/strategy (`sobol`, `lhs`, `gfp`, `best-candidate`, `maxpro`). |
| configuration / config | 設定 | Use 設定 for method config (`config`). |
| criterion | 基準 | Use 基準 for selection/optimization criterion (`maximin`, `maxpro`). |
| quality metric | 品質指標 | Use 品質指標 for evaluation metrics (`QualityReport`: 品質レポート). |
| discrepancy (centered discrepancy) | 乖離度（中心化 L2 乖離度） | Use 中心化乖離度 or 中心化 L2 乖離度 for `centered_discrepancy`. |
| covering radius | 被覆半径 | Use 被覆半径 for `covering_radius` (fill distance). |
| minimum distance | 最小距離 | Use 最小距離 for `min_distance`. |
| projection | 射影 | Use 射影 for `projection` (e.g. 2次元射影最小距離 for `projection_2d_min_distance`). |
| subset of dimensions | 座標軸の組み合わせからなる部分空間 | For coordinate-aligned projections (e.g. MaxPro); avoid 「任意の次元の部分空間」, which suggests arbitrary rotated subspaces. |
| nearest-neighbor distance | 最近傍距離 | Use 最近傍距離 for nearest-neighbor distance. |
| reproducibility | 再現性 | Use 再現性 for determinism and exact reload/regeneration behavior. |
| stratification / stratum (strata) | 層化 / 層（区間） | Use 層化 for stratification and 層 for strata (e.g. 層被覆). |
| Pareto front / Pareto-optimal | パレートフロント / パレート最適 | Used in method comparison rankings. |
| scatter-plot matrix | 散布図行列 | Used for pairwise scatter plots with diagonal histograms. |
| annealing (simulated annealing) | アニーリング（焼きなまし法） | Used in MaxPro optimization description. |
| scrambling | スクランブリング | Used for scrambled Sobol' / LHS sequences. |
| low-discrepancy sequence | 低乖離度列 | Used for Sobol' sequence descriptions. |
| Latin hypercube | ラテン超方格 | Used for LHS / MaxPro initial designs. |
| continuous refinement | 連続最適化 | Used for MaxPro Stage 2 (L-BFGS-B). |
| discrete grid | 離散格子 | Used for discrete candidate grids in `select` / `constraints`. |
| probe points | プローブ点 | Fixed points used to estimate `covering_radius`. |
| fill distance | 充填距離 | Synonym for `covering_radius`. |
| swap | スワップ | Used for column-value exchanges in LHS (`random-cd`) and MaxPro Stage 1. |

# Bilingual Terminology Glossary (English and Japanese)

## 1. Purpose and scope

This glossary is the canonical bilingual (English and Japanese) terminology
reference for `optiseed` user-facing text:

- **User documentation**: English sources (`docs/*.rst`) and Japanese gettext
  catalogs (`docs/locale/ja/LC_MESSAGES/**/*.po`).
- **GUI text**: English and Japanese message catalogs
  (`src/optiseed/gui/i18n/en.py` and `src/optiseed/gui/i18n/ja.py`).

The Python API reference (`docs/api.rst` and autosummary-generated API pages)
stays in English only.

The audience for the user docs and the GUI is engineers and researchers who are
not experts in design of experiments. Keep explanations plain and practical.

The GUI is localized in both English and Japanese. Both GUI catalogs follow
this glossary, and the user docs in each language must match the localized GUI
labels verbatim.

## 2. Style guidelines

- **Plain wording for non-experts**: Prefer everyday, clear phrasing in both
  English and Japanese. Avoid stiff or uncommon statistical jargon unless the
  term is explicitly kept below.
- **Japanese tone**: Write Japanese sentences in polite, clear
  **です・ます調**. Use concise noun phrases for GUI labels, table headers, and
  headings.
- **Explain kept technical terms once**: Each kept technical term (Section 5)
  is explained once, at the place listed in Section 5 (mostly
  `docs/overview.rst`). Other
  documentation pages use the term without repeating a parenthetical gloss;
  link to `:doc:`overview`` or `:doc:`methods/metrics`` where helpful.
- **Plain, but not padded**: Do not restate a sentence in other words, and do
  not add reassurances such as "no expert knowledge is needed".
- **One place per topic**: Explain each topic on one page and link to it from
  the others; look for an existing explanation before adding one. Topic pages do
  not repeat the reproducibility rules or describe the GUI, which have their own
  pages. Do not write how-tos for rare needs.
- **Internals stay out of the user docs**: Implementation details and
  performance figures belong in `devdocs/`.
- **Parallel form**: Give items of the same kind (list entries, sections,
  flowchart branches) the same form. When listing choices, put the default first.
- **American English** in all English text.
- **One concept = one term**: Always use the same term for the same concept. Do
  not swap in synonyms for stylistic variety (for example, do not alternate
  between 均一, 均等, and 一様 for uniformity).
- **Method names**: Keep algorithm and method display names in English
  (`Sobol'`, `LHS`, `GFP`, `MaxPro`, `Best Candidate`, and `Latin hypercube`).
  In Japanese prose, write `Latin hypercube（LHS）` rather than translating it.
- **Fixed identifiers**: Never translate or rename Python API names, method and
  criterion identifiers, config or metric field names, CSV/JSON keys and
  columns, the GUI parameter table's column headers and kind values, or library
  error messages (Section 3). Display headers of GUI result tables (such as
  `metric` and `value` in the quality report and `average rank` and `Pareto`
  in the comparison table) are
  ordinary labels and are localized with the terms in Section 4.

## 3. Fixed identifiers (never translated or renamed)

Leave all of the following verbatim in English in both English and Japanese
documentation and GUI text:

- **Python API names**: classes, functions, methods, and attributes, such as
  `Space`, `Space.from_parameters`, `Space.to_unit_cube`, `Space.from_unit_cube`,
  `Space.to_records`, `Space.from_records`, `Continuous`, `Integer`,
  `Discrete`, `Categorical`, `Boolean`, `Design`, `QualityReport`, `Selection`,
  `FeasibleCandidates`, `ConstraintExpression`, `SobolConfig`, `LHSConfig`,
  `GFPConfig`, `BestCandidateConfig`, `MaxProConfig`, `SelectConfig`,
  `FeasibleConfig`, `sample()`, `augment()`, `select()`, `evaluate()`,
  `evaluate_points()`, `feasible_candidates()`, `parse_constraint()`,
  `make_config()`, `list_methods()`, `list_augment_methods()`, `save_design()`,
  `load_design()`, `save_points()`, `load_points()`, `save_space()`, and
  `load_space()`.
- **Method identifiers**: `sobol`, `lhs`, `gfp`, `best-candidate`, `maxpro`.
- **Criterion identifiers**: `maximin`, `maxpro`.
- **Config field names and literal option values**: `scramble`, `optimization`
  (`"random-cd"`, `None`), `candidate_ratio`, `candidates_per_point`,
  `swap_iterations`, `continuous`, `max_iterations`, `criterion`,
  `max_candidates`, `sampler` (`"auto"`, `"rejection"`, `"hit-and-run"`).
- **Metric and report field names**: `n_samples`, `n_dim`,
  `centered_discrepancy`, `min_distance`, `covering_radius`,
  `projection_2d_min_distance`, `maxpro_criterion`.
- **Result attributes**: `points`, `seed`, `n_existing`, `indices`,
  `n_evaluated`, `n_accepted`, `feasible_fraction`, and `constraint_text`
  (attributes of `Design`, `Selection`, and `FeasibleCandidates`).
- **CSV and JSON keys and columns**: `schema_version`, `versions`, `method`,
  `config`, `seed`, `rng`, `space`, `bounds`, `names`, `parameters`, `points`,
  `n_existing`, `index`, `role`, and user-defined or default dimension names
  (`x0`, `x1`, ...). The GUI comparison downloads also use the fixed column
  names `repeat`, `repeats`, `n_samples`, `time_s`, `time_s_mean`, `mean_rank`,
  `pareto`, `focus`, and the `_mean` / `_sd` suffixes on metric names. The CSV
  header `mean_rank` stays as is even though the displayed label is
  `average rank` / `平均順位`.
- **GUI parameter table columns and kind values**:
  - Column headers: `name`, `kind`, `lower`, `upper`, `levels`.
  - Kind values: `continuous`, `continuous-log`, `integer`, `discrete`,
    `categorical`, `boolean`.
- **Library error messages**: `ValueError` and `RuntimeError` messages raised
  by `optiseed` stay in English and are displayed verbatim.

## 4. Term tables

Where the English wording differs between the user docs and GUI labels, both
forms are shown and clarified in the **Notes** column.

### Core concepts

| English | 日本語 | Where (GUI / docs / both) | Notes |
| --- | --- | --- | --- |
| design (docs) / initial points, generated points (GUI and prose) | *(by context)* 初期点 / 生成した点 / 既存の点と新しい点を合わせた全体 / 点群 | both | English keeps `design` in docs, explained once (Section 5); GUI labels and general prose prefer `initial points` or `generated points`. In Japanese, never use `計画`, `初期計画`, or `点セット`: translate by context (`初期計画` becomes `初期点`), and use `点群` only when a single noun for the whole set is unavoidable. |
| space-filling | 空間充填 | both | Keep both terms; explain once (Section 5). Do not replace `空間充填` with `むらなく広がる` in general prose. |
| point / points | 点 | both | Avoid `点集合`. |
| existing points | 既存の点 | both | Do not use `既存点`. |
| new points | 新しい点 | both | Points added around existing points. |
| candidate | 候補点 | both | A point considered for selection. |
| candidate pool | 候補プール | both | Candidates generated in the search space (or uploaded). Do not use `候補集合`. |
| seed | シード | both | Explain once (Section 5). |
| seed used | 使用したシード | both | Replaces `effective seed` / `実効シード` for `design.seed` and `pool.seed`. |
| 0–1 normalized coordinates | 0〜1 に正規化した座標 | both | Replaces `unit cube` / `単位超立方体`. Mention `unit cube` once in the Python docs next to `Space.to_unit_cube`. |
| original values | 元の値 | both | Replaces `original coordinates`, `real units`, `original units`, and `実座標`. |

### Search space and parameters

| English | 日本語 | Where (GUI / docs / both) | Notes |
| --- | --- | --- | --- |
| search space / space | 探索空間 / 空間 | both | Keep. Use `探索空間` for `Space` and on first mention; `空間` when brief. |
| Parameters | パラメータ | both | GUI sidebar table title (replaces `Bounds` / `範囲`); also used when referring to the table in docs. |
| bounds | 範囲 | both | Use only for numeric lower/upper limits, not for the whole parameter table. |
| lower / upper | 下限 / 上限 | both | Keep. The GUI table column headers `lower` and `upper` stay English. |
| dimension | 次元 | both | Keep; `parameter` / `パラメータ` is allowed in user-facing explanations. |
| continuous | 連続値 | both | GUI `kind` value `continuous` stays English. |
| log scale | 対数スケール | both | A continuous parameter with `scale="log"`. GUI `kind` value `continuous-log` stays English; explain it as a range spanning several orders of magnitude / 何桁にもわたる範囲. |
| integer | 整数 | both | GUI `kind` value `integer` stays English. |
| discrete | 離散値 | both | GUI `kind` value `discrete` stays English. |
| categorical | カテゴリ | both | GUI `kind` value `categorical` stays English. |
| boolean | 真偽値 | both | Unify on `真偽値`; do not use `真偽` or `ブール`. GUI `kind` value `boolean` stays English. |
| levels | 水準 | both | Keep both terms; explain once (Section 5). GUI table column header `levels` stays English. |
| categorical and boolean | カテゴリ・真偽値 | both | Replaces `nominal columns` / `名義`. Do not use `名義`. |
| mixed space | 混合空間 | both | Keep; explain once (Section 5). |

### Workflows and GUI tabs

| English | 日本語 | Where (GUI / docs / both) | Notes |
| --- | --- | --- | --- |
| generate | 生成 | both | GUI and general prose use `generate` / `生成`; use `sample()` only when naming the Python API. Do not use `サンプリング` in the GUI. |
| Generate | 生成 | both | GUI tab name and action button label. |
| Compare methods / Compare | 手法の比較 / 比較 | both | GUI tab name (`Compare methods` / `手法の比較`) and action button (`Compare` / `比較`). |
| Add points / Add (GUI); `augment()` (docs) | 点の追加 / 追加 | both | GUI tab (`Add points` / `点の追加`) and action button (`Add` / `追加`). Docs name the API as `augment()`. Do not use `追加配置`. |
| Constraints & Select / Select | 制約・候補から選択 / 選択 | both | GUI tab (`Constraints & Select` / `制約・候補から選択`); action button stays `Select` / `選択`. Docs name the API as `select()`. |
| constraint | 制約 | both | Keep. |
| linear equality between numeric parameters | 数値パラメータの線形の等式 | both | A constraint line such as `a + b + c == 1`. Name the numeric parameters so that it is not confused with a categorical comparison such as `solver == "a"`. |
| Generating points under constraints | 制約を満たす点の生成 | both | Docs page title and GUI manual link (replaces `Constrained designs` / `制約付き計画`). |
| feasible / feasible region | 制約を満たす / 制約を満たす範囲 | both | English keeps `feasible` / `feasible region`. Japanese uses `制約を満たす` / `制約を満たす範囲`; do not use `実行可能`. |

### Methods and settings

| English | 日本語 | Where (GUI / docs / both) | Notes |
| --- | --- | --- | --- |
| method | 手法 | both | Keep. |
| Shared settings | 共通設定 | both | GUI sidebar header (replaces `Settings` / `設定`). |
| Method options | 手法の設定 | both | GUI per-method configuration label (replaces `Config` / `設定`). API argument/field `config` stays English. |
| criterion | 基準 | both | Keep. |
| Repeats | 試行回数 | both | Compare tab repeat count. English stays `Repeats`; Japanese uses `試行回数` (do not use `反復回数`, which is reserved for MaxPro `max_iterations`). |
| `max_iterations` (maximum iterations) | 最大反復回数 | both | MaxPro L-BFGS-B iteration limit. `反復回数` stays reserved for iterative optimization steps, distinct from Compare tab `試行回数`. |
| All metrics | すべての指標 | both | Compare tab `Focus` option. |
| Coverage | 被覆 | both | Keep. Compare tab `Focus` option. |
| Projection | 射影 | both | Compare tab `Focus` option. |
| Uniformity | 一様性 | both | Compare tab `Focus` option. |
| Latin hypercube | Latin hypercube（LHS） | both | Keep method names in English; write `Latin hypercube（LHS）` in Japanese prose. Do not use `ラテン超方格`. |

### Quality metrics and charts

| English | 日本語 | Where (GUI / docs / both) | Notes |
| --- | --- | --- | --- |
| quality / quality report / quality metric | 品質 / 品質レポート / 品質指標 | both | Keep. |
| minimum distance | 最小距離 | both | Corresponds to `min_distance`. Explain once (Section 5). |
| covering radius | 被覆半径 | both | Corresponds to `covering_radius`. Explain once (Section 5). |
| centered discrepancy | 中心化乖離度 | both | Corresponds to `centered_discrepancy`. Explain once (Section 5). |
| minimum distance over 2-D projections | 2 次元射影での最小距離 | both | Corresponds to `projection_2d_min_distance`. Explain `projection` / `射影` once (Section 5). |
| MaxPro criterion | MaxPro 基準 | both | Keep; corresponds to `maxpro_criterion`. Do not call it `MaxPro score`. |
| nearest-neighbor distance | 最も近い点までの距離 | both | English keeps `nearest-neighbor distance`; Japanese uses `最も近い点までの距離` (do not use `最近傍距離`). |
| intervals / interval coverage | 区間 / 区間の埋まり具合 | both | Replaces `strata` / `strata coverage` and `層` / `層被覆`. |
| Pareto / Pareto-optimal | パレート / パレート最適 | both | Keep; explain once (Section 5). |
| average rank | 平均順位 | both | Replaces `mean rank` in English. |
| scatter-plot matrix | 散布図行列 | both | Keep. |
| uniform / uniformity | 一様 / 一様性 | both | Metric group is `一様性`. Do not mix `均一` or `均等` for the same idea. |
| `role` (legend title) | 種別 | both | Japanese display legend title for the `role` column (replaces `役割`). The column name `role` itself stays English. |
| generated (chart role) | 生成した点 | both | Chart legend label for the `design` role (replaces `design` / `計画`). |
| existing (chart role) | 既存の点 | both | Chart legend label for existing points (replaces `既存点`). |
| new (chart role) | 新しい点 | both | Chart legend label for newly added points. |
| selected (chart role) | 選択した点 | both | Chart legend label for selected points. |
| candidate (chart role) | 候補点 | both | Chart legend label for unselected candidates. |
| Original (chart coordinates) | 元の値 | both | Coordinate view toggle in charts (replaces `Real` / `実座標`). |
| 0–1 normalized (chart coordinates) | 0〜1 に正規化 | both | Coordinate view toggle in charts (replaces `Unit cube` / `単位超立方体`). |

### Files and reproducibility

| English | 日本語 | Where (GUI / docs / both) | Notes |
| --- | --- | --- | --- |
| design JSON (docs) / Result (JSON) (GUI) | 結果（JSON） | both | English docs keep `design JSON`; GUI download/upload labels use `Result (JSON)` / `結果（JSON）`. |
| points CSV | 点データ（CSV） | both | Saved/loaded by `save_points()` / `load_points()`. |
| space JSON | 探索空間（JSON） | both | Saved/loaded by `save_space()` / `load_space()`. |
| default | デフォルト | both | Do not use `既定値`. |
| reproducibility | 再現性 | both | Keep. |

### GUI-only labels

| English | 日本語 | Where (GUI / docs / both) | Notes |
| --- | --- | --- | --- |
| Search limit | 探索の上限 | GUI | Constraints & Select tab expander/section (replaces `Generation budget` / `生成の上限`). |
| Maximum points to test | 試す点の最大数 | GUI | Constraints & Select tab input for `FeasibleConfig.max_candidates` (replaces `Maximum points evaluated` / `評価する点の最大数`). |
| Sampling method | サンプリング方法 | GUI | Constraints & Select tab choice for `FeasibleConfig.sampler`. Options: `Automatic` / `自動`, `Test random points (rejection)` / `ランダムな点を試す（rejection）`, `Walk inside the constraints (hit-and-run)` / `制約の内側を移動する（hit-and-run）`; the identifiers `rejection` and `hit-and-run` stay English. |

### Technical terms (methods pages and `devdocs/` only)

These terms are kept for algorithm explanations on methods pages and in
`devdocs/`. Do not introduce them into GUI labels or basic workflow text.

| English | 日本語 | Where (GUI / docs / both) | Notes |
| --- | --- | --- | --- |
| annealing (simulated annealing) | アニーリング（焼きなまし法） | docs (methods) / devdocs | MaxPro Stage 1 optimization; not for the GUI. |
| scrambling | スクランブリング | docs (methods) / devdocs | Scrambled Sobol' and LHS sequences; not for the GUI. |
| low-discrepancy sequence | 低乖離度列 | docs (methods) / devdocs | Sobol' sequence descriptions; not for the GUI. |
| continuous refinement | 連続最適化 | docs (methods) / devdocs | MaxPro Stage 2 (L-BFGS-B); not for the GUI. |
| swap | スワップ | docs (methods) / devdocs | Column-value exchanges in LHS (`random-cd`) and MaxPro Stage 1; not for the GUI. |
| probe points | プローブ点 | docs (methods) / devdocs | Fixed points used to estimate `covering_radius`; not for the GUI. |
| fill distance | 充填距離 | docs (methods) / devdocs | Literature synonym for `covering_radius`; not for the GUI. |
| discrete grid | 離散格子 | docs (methods) / devdocs | Discrete candidate grids in `select` / constraints docs; not for the GUI. |
| subset of dimensions | 座標軸の組み合わせからなる部分空間 | docs (methods) / devdocs | Coordinate-aligned projections (e.g., MaxPro); avoid 「任意の次元の部分空間」, which suggests arbitrary rotated subspaces. Not for the GUI. |

## 5. Terms kept as technical names (explained once)

Each term below is explained **once**, at these places:

- `docs/overview.rst`: `space-filling` in "What is an initial design?";
  `design`, `seed`, `levels`, and `mixed space` in "Basic concepts", where the
  quality metrics are also summarized in one sentence.
- `docs/parameter-types.rst`: `mixed space` and `levels` once more, because
  that page defines parameter kinds in full.
- `docs/methods/metrics.rst`: each quality metric (`minimum distance`,
  `covering radius`, `centered discrepancy`, `projection`, `MaxPro criterion`).
- `docs/gui.rst`: `Pareto-optimal`, where the comparison ranking introduces it.

Other documentation pages
use the term without a parenthetical gloss (a link such as `:doc:`overview`` or
`:doc:`methods/metrics`` is fine where useful). Use these phrasings where each
term is defined:

| Term (EN / JA) | Plain explanation (English) | Plain explanation (日本語) |
| --- | --- | --- |
| `design` / *(by context)* | A generated set of points together with its settings and seed. | *(日本語では単一の訳語を固定せず、文脈に応じて「初期点」「生成した点」などと書く)* |
| `space-filling` / `空間充填` | Points spread evenly over the whole search space. | 探索空間全体にむらなく広がること。 |
| `seed` / `シード` | The starting value of the random number generator. | 乱数の初期値。 |
| `levels` / `水準` | The values a non-continuous parameter can take, such as the listed numbers of a discrete parameter or the choices of a categorical parameter. | 連続値以外のパラメータが取れる値。離散値パラメータに並べた数値や、カテゴリパラメータの選択肢など。 |
| `mixed space` / `混合空間` | A search space with at least one parameter that is not continuous. | 連続値以外のパラメータを 1 つ以上含む探索空間。 |
| `minimum distance` / `最小距離` | The smallest distance between any two points. | いちばん近い 2 点の間の距離。 |
| `covering radius` / `被覆半径` | The size of the largest empty gap: how far the spot farthest from every point is from its nearest point (an estimate). | いちばん大きな空白の大きさ。探索空間の中で点からいちばん離れた場所と、そこから最も近い点との距離（推定値）です。 |
| `centered discrepancy` / `中心化乖離度` | How far the points are from perfectly uniform. | 一様からのずれの大きさ。 |
| `projection` / `射影` | Looking at only two parameters at a time (or a subset of parameters). | 2 つのパラメータだけを取り出して見ること（一部のパラメータだけに着目すること）。 |
| `MaxPro criterion` / `MaxPro 基準` | A measure of how well points stay spread out across every combination of parameters (lower is better). | どのパラメータの組み合わせで見ても点が重ならず広がっているかを測る指標（小さいほど良い）。 |
| `Pareto-optimal` / `パレート最適` | No other compared method is at least as good on every chosen metric and better on at least one. | 選んだすべての指標で同等以上で、少なくとも 1 つの指標で上回るほかの手法がないこと。 |

## 6. Spelling unification (do not use → use)

### English

| Do not use | Use | Context / notes |
| --- | --- | --- |
| `effective seed` | `seed used` | User docs and GUI. |
| `unit cube` | `0–1 normalized coordinates` (prose) / `0–1 normalized` (chart toggle) | Mention `unit cube` once in Python docs next to `Space.to_unit_cube`. |
| `original coordinates`, `real units`, `original units`, `Real` | `original values` (prose) / `Original` (chart toggle) | User docs and GUI. |
| `Bounds` (table title) | `Parameters` | GUI sidebar table title; keep `bounds` for numeric lower/upper limits only. |
| `nominal columns` | `categorical and boolean` | User docs and GUI. |
| `sample` (in GUI or general prose) | `generate` | Use `sample()` only when naming the Python API. |
| `Augment` (GUI tab / button) | `Add points` (tab) / `Add` (button) | Docs name the API as `augment()`. |
| `Select` (GUI tab title) | `Constraints & Select` | Keep `Select` for the action button. |
| `Constrained designs` | `Generating points under constraints` | Docs page title and GUI manual link. |
| `Settings` (sidebar header) | `Shared settings` | GUI sidebar header. |
| `Config` (GUI per-method label) | `Method options` | GUI per-method widgets; keep `config` for the API field/argument. |
| `MaxPro score` | `MaxPro criterion` | Everywhere. |
| `strata` / `strata coverage` | `intervals` / `interval coverage` | User docs and GUI. |
| `mean rank` | `average rank` | User docs and GUI. |
| `design` (chart legend role) | `generated` | Chart legend role label. |
| `design JSON` (GUI label) | `Result (JSON)` | Keep `design JSON` in English docs. |
| `Generation budget` | `Search limit` | GUI Constraints & Select tab. |
| `Maximum points evaluated` | `Maximum points to test` | GUI Constraints & Select tab. |

### Japanese

| Do not use | Use | Context / notes |
| --- | --- | --- |
| `計画`, `点セット` | *(by context)* `初期点`, `生成した点`, `既存の点と新しい点を合わせた全体`, or `点群` | Use `点群` only when a single noun for the whole set is unavoidable. |
| `初期計画` | `初期点` | Everywhere. |
| `点集合` | `点` (or `点群` when unavoidable) | Everywhere. |
| `既存点` | `既存の点` | Everywhere. |
| `候補集合` | `候補プール` | Everywhere. |
| `実効シード` | `使用したシード` | Everywhere. |
| `単位超立方体` | `0〜1 に正規化した座標` (prose) / `0〜1 に正規化` (chart toggle) | Everywhere in user docs and GUI. |
| `実座標` | `元の値` | Everywhere. |
| `範囲` (sidebar table title) | `パラメータ` | Applies to the table title only. `範囲` still translates `bounds` (numeric lower/upper limits) and appears in phrases such as `制約を満たす範囲`. |
| `真偽`, `ブール` | `真偽値` | Unify on `真偽値`. |
| `名義` | `カテゴリ・真偽値` | Everywhere. |
| `サンプリング` (in the GUI) | `生成` | GUI text. |
| `追加配置` | `点の追加` (tab) / `追加` (button) | Everywhere. |
| `制約付き計画` | `制約を満たす点の生成` | Page title and prose. |
| `実行可能`, `実行可能領域` | `制約を満たす`, `制約を満たす範囲` | Everywhere in user docs and GUI. |
| `設定` (sidebar / per-method headers) | `共通設定` (sidebar) / `手法の設定` (per-method) | GUI headers and doc references. |
| `反復回数` (for Compare repeats) | `試行回数` | Keep `最大反復回数` for MaxPro `max_iterations` only. |
| `ラテン超方格` | `Latin hypercube（LHS）` | Everywhere. |
| `最近傍距離` | `最も近い点までの距離` | Everywhere. |
| `層`, `層被覆` | `区間`, `区間の埋まり具合` | Everywhere. |
| `均一`, `均等` (for uniformity) | `一様` / `一様性` | Do not mix synonyms for uniformity. |
| `役割` (chart legend title for `role`) | `種別` | Keep the column identifier `role` in English. |
| `計画` (chart legend role) | `生成した点` | Chart legend role label. |
| `既定値` | `デフォルト` | Everywhere. |
| `生成の上限` | `探索の上限` | GUI Constraints & Select tab. |
| `評価する点の最大数` | `試す点の最大数` | GUI Constraints & Select tab. |
| `むらなく広がる` (replacing `空間充填`) | `空間充填` | Use `探索空間全体にむらなく広がること` only where `空間充填` is defined (Section 5). |
| `任意の次元の部分空間` | `座標軸の組み合わせからなる部分空間` | Methods pages and `devdocs/` only. |

"""Japanese message catalog of the GUI.

It has the keys and placeholders of :mod:`optiseed.gui.i18n.en` and follows
``devdocs/i18n-glossary.md``: sentences in です・ます調, concise noun phrases
for labels, and method names, identifiers and library error messages in
English.
"""

from __future__ import annotations

from typing import Final

MESSAGES: Final[dict[str, str]] = {
    # Page and language selector.
    "page.caption": "最適化アルゴリズムのための空間充填初期計画を生成します。",
    "language.label": "Language / 言語",
    # Tabs.
    "tab.generate": "生成",
    "tab.compare": "手法の比較",
    "tab.augment": "追加配置",
    "tab.select": "選択",
    # Search-space section of the main area.
    "space.section": "探索空間: {summary} · {points} · {seed}",
    "space.section.dimension": "1 次元",
    "space.section.dimensions": "{n_dim} 次元",
    "space.section.names": "{dimensions}（{names}）",
    "space.section.invalid": "まだ有効な空間ではありません",
    "space.section.point": "1 点",
    "space.section.points": "{n_samples} 点",
    "space.section.seed": "シード {seed}",
    "space.section.seed.random": "シードはランダム",
    "space.section.seed.invalid": "シードが無効",
    # Inputs of the search-space section.
    "sidebar.n_samples": "点の数",
    "sidebar.seed": "シード",
    "sidebar.seed.help": (
        "0 から 2^63 - 1 までの整数です。空欄にすると新しいシードを自動で選びます。"
    ),
    "sidebar.bounds": "範囲",
    "sidebar.bounds.help": (
        "1 行が 1 次元です。多数の次元は、表計算ソフトなどからコピーしたタブ区切りの"
        "行を、name, kind, lower, upper, levels の 5 列で見出し行なしに、最初の "
        "name のセルから貼り付けます。行は必要に応じて追加されます。kind は "
        "continuous, integer, discrete, categorical, boolean のみ、数値は半角数字"
        "のみを受け付け、ほかの値を貼り付けても無視されます。下で探索空間の JSON "
        "ファイルを読み込んだりダウンロードしたりすることもできます。"
    ),
    "sidebar.bounds.name.help": (
        "省略可能です。名前はすべての行に付けるか、どの行にも付けないでください。"
        "貼り付けはこの列から始めます。"
    ),
    "sidebar.bounds.kind.help": (
        "continuous と integer は lower と upper、discrete と categorical は "
        "levels を使います。boolean は名前だけで定義できます。型を変えると、"
        "その型で使わない値は消去されます。受け付けるのはこの 5 つの型だけで、"
        "ほかの値を貼り付けても無視されます。"
    ),
    "sidebar.bounds.number.help": (
        "-1.5 や 1e3 のような半角数字の数値です。ほかの値（全角数字や − 記号など）"
        "を貼り付けても無視されます。"
    ),
    "sidebar.bounds.levels.help": (
        "JSON 配列です。discrete は [0, 1, 3] のような昇順の数値、categorical は "
        '["low", "high"] のようなテキストのラベルを並べます。'
    ),
    "sidebar.bounds.fill": "表の一括入力・読み込み・保存",
    "sidebar.bounds.fill.n_dim": "次元数",
    "sidebar.bounds.fill.lower": "下限",
    "sidebar.bounds.fill.upper": "上限",
    "sidebar.bounds.fill.button": "表に入力",
    "sidebar.bounds.upload": "探索空間または計画の JSON を読み込む",
    "sidebar.bounds.upload.help": (
        '{{"bounds": [[0, 1], [-5, 5]], "names": ["a", "b"]}} のような探索空間'
        "ファイル（optiseed.load_space が読む形式）、または optiseed で"
        "保存した計画の JSON です。"
    ),
    "sidebar.bounds.download": "探索空間をダウンロード（JSON）",
    "sidebar.bounds.download.help": (
        "表を探索空間ファイル（optiseed.save_space が書く形式）として保存します。"
        "optiseed.load_space や上の読み込み欄で読み戻せます。"
        "表が有効なときに使えます。"
    ),
    "sidebar.bounds.invalid": "表はまだ有効な探索空間ではありません: {message}",
    "sidebar.bounds.misaligned": (
        "{rows} 行目: 名前が数値か 'name' なので、貼り付けがずれている可能性が"
        "あります。5 列（name, kind, lower, upper, levels）を見出し行なしで、"
        "最初の name のセルから貼り付けてください。"
    ),
    "sidebar.bounds.loaded": "{name} から {n_dim} 次元を読み込みました。",
    # Shared hints and errors.
    "common.error": "エラー: {message}",
    "common.constrained_hint": (
        "制約が必要な場合は、「選択」タブで制約領域の中に点を生成できます。"
    ),
    "common.invalid_bounds": "先に探索空間の範囲を修正してください。",
    "common.no_candidates": (
        "先に候補点のファイル（CSV または計画の JSON）をアップロードしてください。"
    ),
    "common.method": "手法",
    "common.config": "設定",
    "common.effective_seed": "実効シード: `{seed}`",
    "common.config_repr": "設定: `{config}`",
    "common.quality": "品質",
    # Method config widgets.
    "config.auto": "自動",
    "config.auto.help": "点の数と次元数から swap_iterations を自動で決めます。",
    "config.sobol.scramble.help": (
        "均一な被覆を保ったまま Sobol' 列をランダム化します。"
        "オフにすると決定的な基本列を使います。"
    ),
    "config.lhs.optimization.help": (
        "'random-cd' を選ぶと座標の入れ替えで一様性を改善します。"
        "'None' では基本的な Latin hypercube になります。"
    ),
    "config.lhs.scramble.help": (
        "各点を区間内のランダムな位置に置きます。オフにすると区間の中央に置きます。"
    ),
    "config.gfp.candidate_ratio.help": (
        "計画の点 1 つあたりに生成するランダムな候補点の数です。"
        "大きくすると点の間隔が広がることがありますが、計算コストが増えます。"
    ),
    "config.best-candidate.candidates_per_point.help": (
        "新しい点 1 つあたりに評価する新しい候補点の倍率です。"
        "大きくすると点の間隔が改善することがありますが、大きな計画では遅くなります。"
    ),
    "config.maxpro.swap_iterations.help": (
        "ステージ 1 の座標入れ替えの回数です。"
        "「自動」をオンのままにすると、問題の規模に応じて自動で決まります。"
    ),
    "config.maxpro.continuous.help": (
        "ステージ 1 の後に L-BFGS-B による連続的な改良を実行します。"
        "オフにすると大きな計画を高速化できます。"
    ),
    "config.maxpro.max_iterations.help": (
        "連続的な改良を有効にしたときの L-BFGS-B の最大反復回数です。"
    ),
    # MaxPro runtime warning.
    "runtime.maxpro_warning": (
        "この計画の MaxPro には{duration}かかる可能性があります（大まかな見積もりで、"
        "マシンにより異なります）。高速化するには、{advice}。"
    ),
    "runtime.advice.continuous": (
        "continuous をオフにするか、点の数を減らしてください"
    ),
    "runtime.advice.discrete": "点の数か swap_iterations を減らしてください",
    "runtime.seconds": "約 {n} 秒",
    "runtime.minutes": "約 {n} 分",
    # Generate tab.
    "generate.button": "生成",
    "generate.spinner": "生成しています...",
    "generate.empty": "入力を設定して「生成」を押してください。",
    "generate.stale": (
        "空間が変更されました。現在の空間で生成するには「生成」を押してください。"
    ),
    "generate.subheader": "{n_samples} 点（{method}）",
    "generate.download_json": "計画をダウンロード（JSON）",
    "generate.download_csv": "点をダウンロード（CSV）",
    # Distribution plots.
    "plot.distribution": "分布",
    "plot.coordinates": "座標",
    "plot.coordinates.real": "実座標",
    "plot.coordinates.unit_cube": "単位超立方体",
    "plot.dimensions": "次元",
    "plot.bins.one_per_point": (
        "範囲を点の数と同じ {bins} 個の等幅ビンに分割します"
        "（Latin hypercube では各ビンに 1 点ずつ入ります）"
    ),
    "plot.bins.strata": (
        "範囲を {bins} 個の等幅ビンに分割しています。下の表は {n_samples} 個の"
        "等間隔の層を正確に数えます"
    ),
    "plot.matrix_caption": (
        "下三角は各次元ペアの散布図、対角はヒストグラムです。ヒストグラムは{bins}。"
    ),
    "plot.shown_points": (
        "応答性のため、散布図には {total} 点のうち {shown} 点を表示しています。"
        "ヒストグラムと品質指標はすべての点を使います。"
    ),
    "plot.shown_background": (
        "応答性のため、散布図には選択されなかった候補点 {total} 個のうち "
        "{shown} 個を表示しています。"
    ),
    "plot.levels_caption": (
        "カテゴリと真偽の次元は水準を宣言順に表示します。対角のグラフは水準ごとの"
        "点の数を数え、層被覆の表には含めません。"
    ),
    "plot.strata": "**層被覆（{n_samples} 個の等間隔の層）**",
    "plot.no_dimensions": "プロットする次元を 1 つ以上選んでください。",
    "plot.nearest_neighbor": "**最近傍距離**",
    "plot.nearest_neighbor.caption": (
        "各点から最も近い点までの、単位超立方体での距離です。0 に向かう裾は"
        "点が集中していることを示します。空いた領域は品質レポートの "
        "`covering_radius` で確認してください。"
    ),
    "plot.nearest_neighbor.caption.mixed": (
        "各点から最も近い点までの距離を、品質レポートと同じ方法で測ります。"
        "数値の差は宣言した範囲に対する比、カテゴリや真偽の値の違いは 1 です。"
        "0 に向かう裾は点が集中していることを示します。空いた領域は品質レポートの "
        "`covering_radius` で確認してください。"
    ),
    # Chart axis, legend and tooltip titles.
    "chart.count": "度数",
    "chart.points": "点",
    "chart.from": "始点",
    "chart.to": "終点",
    "chart.role": "役割",
    "chart.nearest_neighbor": "最近傍距離（単位超立方体）",
    "chart.nearest_neighbor.mixed": "最近傍距離（正規化）",
    # Legend and tooltip labels of the point roles (charts.*_ROLE).
    "chart.role.design": "計画",
    "chart.role.existing": "既存点",
    "chart.role.new": "新しい点",
    "chart.role.selected": "選択した点",
    "chart.role.candidate": "候補点",
    # Display column headers of the result tables (not of downloaded files).
    "table.metric": "指標",
    "table.value": "値",
    # Metrics that are not defined for the kinds of a space.
    "metrics.not_applicable": "対象外",
    "metrics.not_applicable.kinds": (
        "対象外: {metrics} は、すべての次元が連続の探索空間でのみ定義されます。"
    ),
    "metrics.not_applicable.dimensions": (
        "対象外: {metrics} には 2 次元以上が必要です。"
    ),
    "metrics.not_applicable.samples": "対象外: {metrics} には 2 点以上が必要です。",
    "table.method": "手法",
    "table.mean_rank": "平均順位",
    "table.pareto": "パレート",
    "table.time": "時間 [秒]",
    "table.dimension": "次元",
    "table.strata": "層の数",
    "table.one_point": "1 点の層",
    "table.empty": "空の層",
    "table.several_points": "複数点の層",
    "table.with_role": "{role}を含む層",
    # Manual links.
    "docs.manual": "マニュアル",
    "docs.not_built": (
        "マニュアルはまだビルドされていません。リポジトリのルートでビルドし、"
        "optiseed-gui を再起動してください:"
    ),
    "docs.about_method": "{method} について",
    "docs.topic.home": "ホーム",
    "docs.topic.getting_started": "はじめに",
    "docs.topic.gui": "グラフィカルインターフェース",
    "docs.topic.methods": "手法と品質指標",
    "docs.topic.choosing": "手法の選び方",
    "docs.topic.method": "手法: {method}",
    "docs.topic.metrics": "品質指標",
    "docs.topic.augment": "既存点への追加配置",
    "docs.topic.constraints": "制約付き計画",
    "docs.topic.select": "候補点からの選択",
    "docs.topic.reproducibility": "再現性",
    "docs.topic.api": "Python API（英語）",
    # Shared result captions.
    "common.scatter_shapes": "散布図では既存点を白抜きの四角で表示します。",
    "common.load_space": "{name} の探索空間を範囲の表に読み込む",
    # Existing-points input (Augment and Select tabs).
    "points.upload": "点の CSV または計画の JSON を読み込む",
    "points.upload.help": (
        "ヘッダー行が探索空間の次元名と一致する点の CSV（optiseed "
        "が書き出す形式）、または同じ探索空間で optiseed が保存した"
        "計画の JSON です。読み込むと下の表を置き換えます。"
    ),
    "points.fix_bounds.pending": (
        "{name} を読み込んで既存点を入力するには、探索空間の範囲を修正してください。"
    ),
    "points.fix_bounds": "既存点を入力するには、探索空間の範囲を修正してください。",
    "points.mismatch.hint": (
        "既存点は探索空間に属している必要があります。計画の探索空間を"
        "範囲の表に読み込むか、範囲を編集してください。"
    ),
    "points.column_mismatch": (
        "既存点は {n_columns} 列ですが、探索空間は {n_dim} 次元です。"
        "探索空間を元に戻すか、既存点をクリアしてください。"
    ),
    "points.clear_all": "既存点をクリア",
    "points.clear": "クリア",
    "points.count": "既存点 {n} 点。",
    "points.not_loaded": (
        "{name} は読み込まれていません。修正したファイルをアップロードするか、"
        "ファイルを削除するか、現在の表を維持してください。"
    ),
    "points.not_loaded.mismatch": (
        "{name} は読み込まれていません。その探索空間を読み込むか、別のファイルを"
        "アップロードするか、ファイルを削除するか、現在の表を維持してください。"
    ),
    "points.keep": "現在の表を維持",
    "points.loaded": "{name} から {n} 点を読み込みました。",
    # Compare methods tab.
    "compare.caption": (
        "選択したすべての手法で、探索空間と上で指定した点の数・シードを使って"
        "サンプリングし、品質指標を比較します。"
    ),
    "compare.methods": "手法",
    "compare.config": "設定: {method}",
    "compare.repeats": "反復回数",
    "compare.repeats.help": (
        "各手法をこの数のシードでサンプリングし、品質指標を平均します。"
        "1 回目は上で指定したシードを使い、残りはそこから派生したシードを"
        "すべての手法で共通に使います。"
    ),
    "compare.button": "比較",
    "compare.progress": (
        "{method} でサンプリングしています（{count} 件中 {step} 件目{repeat}）..."
    ),
    "compare.progress.repeat": "、{repeats} 回中 {repeat} 回目",
    "compare.spinner": "手法を比較しています...",
    "compare.empty": "手法を選んで「比較」を押してください。",
    "compare.stale": (
        "入力が変更されました。現在の入力で手法を比較するには「比較」を押してください。"
    ),
    "compare.subheader": "{n_samples} 点、{n_methods} 手法{repeats}",
    "compare.subheader.repeats": "、{n_repeats} 回反復",
    "compare.seed_drawn": "（自動で選ばれ、すべての手法で共通）",
    "compare.repeat_seed": "2 回目のシード（派生）: {seeds}",
    "compare.repeat_seeds": "2〜{n_repeats} 回目のシード（派生）: {seeds}",
    "compare.focus": "重視する指標",
    "compare.focus.help": (
        "総合評価に使う品質指標を選びます。パレート（✓）は、ほかのどの手法にも"
        "優越されない手法を示します（優越とは、重視するすべての指標で同等以上、"
        "かつ少なくとも 1 つで真に優れていることです）。平均順位は、重視する"
        "指標での各手法の順位の平均です（1 が最良）。"
    ),
    "compare.focus.all": "すべての指標",
    "compare.focus.coverage": "被覆",
    "compare.focus.projection": "射影",
    "compare.focus.uniformity": "一様性",
    "compare.legend": (
        "↓ は小さいほど良く、↑ は大きいほど良い指標です。{spread}{best} は"
        "各指標の最良値を示し、`None` は未定義を表します。実行時間は参考値です。"
    ),
    "compare.spread": "値は {n_repeats} 回の反復の平均 ± 標準偏差です。",
    "compare.partial": ("1 回以上の反復で未定義だったため未定義: {items}。"),
    "compare.partial.item": "{method} の `{metric}`",
    "compare.assessed": (
        "評価には {metrics} を使います（{pareto} はパレート最適、{best} は"
        "平均順位が最良）。"
    ),
    "compare.not_assessed": "すべての手法で定義される重視指標がありません。",
    "compare.excluded": "除外（一部の手法で未定義）: {metrics}。",
    "compare.ranking": (
        "{assessed}{excluded}順位は比較した手法の間での相対的なもので、実行時間"
        "は含みません。どの問題でも最良となる手法はありません。"
    ),
    "compare.plots_repeat": (
        "グラフには 1 回目の反復（シード {seed}）の計画を表示しています。"
    ),
    "compare.histograms": "手法ごとの、範囲全体での {name} のヒストグラムです。",
    "compare.shown_points": (
        "応答性のため、散布図には各計画 {total} 点のうち {shown} 点を表示して"
        "います。品質指標はすべての点を使います。"
    ),
    "compare.downloads": "ダウンロード",
    "compare.downloads.caption": (
        "品質指標（CSV）は手法と反復ごとに 1 行、サマリー（CSV）は平均・標準偏差"
        "・評価です。計画と点（ZIP にも含まれます）は 1 回目の反復"
        "（シード {seed}）のものです。"
    ),
    "compare.download.metrics": "品質指標（CSV）",
    "compare.download.summary": "サマリー（CSV）",
    "compare.download.zip": "すべて（ZIP）",
    "compare.download.design": "{method} の計画（JSON）",
    "compare.download.points": "{method} の点（CSV）",
    # Augment tab.
    "augment.caption": (
        "既存点を変えずに、その周りに空間充填性の高い新しい点を追加配置します。"
        "探索空間と上で指定したシードを使います。"
    ),
    "augment.existing": "**既存点**",
    "augment.n_new": "新しい点の数",
    "augment.method.help": (
        "Sobol' と LHS（ラテン超方格）の計画は全体の構造に依存するため、"
        "任意の点の周りへの追加配置には使えません。"
    ),
    "augment.button": "追加配置",
    "augment.spinner": "点を追加しています...",
    "augment.empty": "既存点を入力して「追加配置」を押してください。",
    "augment.stale": (
        "入力が変更されました。現在の入力で点を追加するには「追加配置」を"
        "押してください。"
    ),
    "augment.subheader": (
        "{n_samples} 点: 既存点 {n_existing} + 新しい点 {n_new}（{method}）"
    ),
    "augment.colors": (
        "色: 既存点は青、新しい点は赤です。ヒストグラムの棒は役割ごとに"
        "積み上げています。"
    ),
    "augment.quality": "既存点と新しい点を合わせた計画の品質です。",
    "augment.download.json": "計画をダウンロード（JSON）",
    "augment.download.all": "すべての点をダウンロード（CSV）",
    "augment.download.new": "新しい点をダウンロード（CSV）",
    # Select tab.
    "select.caption": (
        "探索空間で生成した候補プール（制約は任意）またはアップロード"
        "したファイルから、空間充填性の高い点を選択します。選択は決定的で、"
        "下の専用の点の数を使います。"
    ),
    "select.docs": "選択について",
    "select.source": "候補点",
    "select.source.help": (
        "探索空間内に生成: 探索空間でスクランブルした Sobol' 列から"
        "実行可能な点をサンプリングします。アップロード: 点の CSV または計画の"
        " JSON から候補点を読み込みます（生成に切り替えるとアップロードした"
        "ファイルは消去されます）。"
    ),
    "select.source.generate": "探索空間内に生成",
    "select.source.upload": "CSV または JSON をアップロード",
    "select.constraints": "制約（任意）",
    "select.constraints.help": (
        "1 行に 1 つの条件を入力します。すべての条件を満たす必要があります。"
        "次元は探索空間の名前（空白や記号を含む名前は "
        "`` `temperature [K]` `` のようにバッククォートで囲みます）か、0 始まりの"
        "番号（`x[0]`、`x[1]`、...）で参照します。使える演算子: `+`、`-`、"
        "`*`、`/`、`**`、比較 `<`、`<=`、`>`、`>=`（`0 <= a - b <= 3` のような"
        "連鎖を含む）、`and`、`or`、`not`、括弧。関数: `abs`、`sqrt`、`exp`、"
        "`log`、`sin`、`cos`、`tan`、`min(...)`、`max(...)`。定数: `pi` と `e`。"
        "`#` 以降はコメントです。"
    ),
    "select.constraints.caption": (
        "1 行に 1 条件で、すべてを満たす必要があります。例: "
        "`a + 10*b <= 100`、`0 <= a - b <= 3`、`sqrt(a) < 2 or b > 1`。"
        "空白を含む名前はバッククォートで囲み、`x[i]` は i 列目、`#` 以降は"
        "コメントです。完全な文法はヘルプアイコンで確認できます。"
    ),
    "select.constraints.placeholder": "1 行に 1 条件。すべての行を満たす必要があります",
    "select.constraints.docs": "制約の文法",
    "select.candidates.upload": "候補点の CSV または計画の JSON を読み込む",
    "select.candidates.upload.help": (
        "ヘッダー行が探索空間の次元名と一致する点の CSV（optiseed "
        "が書き出す形式）、または同じ探索空間で optiseed が保存した"
        "計画の JSON です。各行が候補点で、ファイルの順に 0 から番号が付きます。"
    ),
    "select.candidates.fix_bounds": (
        "{name} の候補点を読み込むには、探索空間の範囲を修正してください。"
    ),
    "select.candidates.count": "{name} から候補点 {n} 個。",
    "select.candidates.mismatch.hint": (
        "候補点は探索空間に属している必要があります。計画の探索空間を"
        "範囲の表に読み込むか、範囲を編集してください。"
    ),
    "select.existing": "**既存点**（任意）",
    "select.existing.caption": (
        "すでに選んだ点です。選択はこれらの点から離れた点を選び、品質レポートには"
        "これらの点も含めます。候補点である必要も、制約を満たす必要もありません。"
    ),
    "select.n": "選択する点の数",
    "select.ratio": "選択する点 1 つあたりの候補点の数",
    "select.ratio.help": (
        "生成する候補プールの大きさを、選択する点の数の倍数で指定します。"
        "10 程度が適しています。大きすぎると maximin の選択が境界に偏ります。"
    ),
    "select.pool": (
        "候補プール: 上で指定したシードで生成する候補点 {n} 個（空欄の場合は"
        "「選択」のたびに新しいシード）。"
    ),
    "select.budget": "生成の上限",
    "select.max_candidates": "評価する点の最大数",
    "select.max_candidates.help": (
        "生成をあきらめるまでに試す候補点の最大数です。制約を満たす領域が"
        "探索空間のごく一部しかない場合は増やしてください。"
    ),
    "select.criterion": "基準",
    "select.criterion.maximin": (
        "各点を、すべての既存点と選択済みの点からできるだけ離れるように選びます。"
    ),
    "select.criterion.maxpro": (
        "座標軸の組み合わせからなるすべての部分空間への射影で、点が均等に広がる"
        "ようにします。"
    ),
    "select.filtered": (
        "アップロードした候補点 {n_uploaded} 個のうち {n_feasible} 個が制約を"
        "満たします。"
    ),
    "select.button": "選択",
    "select.spinner.generate": "候補点を生成して点を選択しています...",
    "select.spinner.upload": "点を選択しています...",
    "select.empty.generate": "入力を設定して「選択」を押してください。",
    "select.empty.upload": "候補点をアップロードして「選択」を押してください。",
    "select.stale": (
        "入力が変更されました。現在の入力で点を選択するには「選択」を押してください。"
    ),
    "select.subheader": (
        "{kind} {n_candidates} 個から {n_samples} 点を選択（{criterion}{existing}）"
    ),
    "select.subheader.generated": "生成した候補点",
    "select.subheader.filtered": (
        "アップロードした {n_uploaded} 個のうち制約を満たす候補点"
    ),
    "select.subheader.uploaded": "候補点",
    "select.subheader.existing": "、既存点 {n_existing} 点を考慮",
    "select.pool.full": "探索空間全体で候補点を {n} 個生成しました（シード {seed}）。",
    "select.pool.constrained": (
        "候補点を {n} 個生成しました（試した {n_evaluated} 点のうち "
        "{n_accepted} 点が実行可能、実行可能率 {percent}%、シード {seed}）。"
    ),
    "select.rows.pool": (
        "行は選択した順です。index は、選択した各点の候補プールのダウンロード"
        "での 0 始まりの行番号です。"
    ),
    "select.rows.file": (
        "行は選択した順です。index は、選択した各点の候補点ファイルでの"
        " 0 始まりの行番号です。"
    ),
    "select.colors": "色: 選択した点は赤です。",
    "select.colors.existing": "色: 既存点は青、選択した点は赤です。",
    "select.colors.background": (
        "色: 選択した点は赤です。選択されなかった候補点は散布図に薄い灰色の"
        "点で表示します。ヒストグラム、層、距離は選択した点だけを含みます。"
    ),
    "select.colors.background.existing": (
        "色: 既存点は青、選択した点は赤です。選択されなかった候補点は散布図に"
        "薄い灰色の点で表示します。ヒストグラム、層、距離は既存点と選択した点"
        "だけを含みます。"
    ),
    "select.quality": "既存点と選択した点を合わせた品質です。",
    "select.download.selected": "選択した点をダウンロード（CSV）",
    "select.download.indices": "選択した index をダウンロード（CSV）",
    "select.download.all": "既存点と選択した点をダウンロード（CSV）",
    "select.download.pool": "候補プールをダウンロード（CSV）",
}
"""Japanese text of every GUI message key."""

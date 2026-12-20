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
    "page.caption": "最適化アルゴリズムのための、空間充填性の高い初期点を生成します。",
    "language.label": "Language / 言語",
    # Tabs.
    "tab.generate": "生成",
    "tab.compare": "手法の比較",
    "tab.augment": "点の追加",
    "tab.select": "制約・候補から選択",
    # Sidebar.
    "sidebar.header": "共通設定",
    "sidebar.n_samples": "点の数",
    "sidebar.seed": "シード",
    "sidebar.seed.help": (
        "0 から 2^63 - 1 までの整数です。空欄にすると新しいシードを自動で選びます。"
    ),
    "sidebar.bounds": "パラメータ",
    "sidebar.bounds.help": (
        "1 行が 1 パラメータです。表計算ソフトから貼り付けるときは、5 列"
        "（name, kind, lower, upper, levels）のタブ区切りの行を見出し行なしで"
        "コピーし、最初の name セルに貼り付けます。行は必要に応じて追加されます。"
        "kind は 6 種類だけ、lower と upper は半角数字だけを受け付けます。"
        "下のメニューから探索空間（JSON）の読み込み・保存もできます。"
    ),
    "sidebar.bounds.name.help": (
        "省略可能です。名前はすべての行に付けるか、どの行にも付けないでください。"
        "貼り付けはこの列から始めます。"
    ),
    "sidebar.bounds.kind.help": (
        "continuous・continuous-log・integer は lower・upper、discrete と "
        "categorical は levels を使います。boolean は名前だけで定義できます。"
        "continuous-log は、範囲が何桁にもわたる正の値（1e-4 から 1e-1 など）"
        "に使います。10 倍ごとの区間にほぼ同じ割合で点が置かれます。kind を変えると"
        "使わないセルは消去され、未対応の貼り付け値は無視されます。"
    ),
    "sidebar.bounds.number.help": (
        "-1.5 や 1e3 のような半角数字の数値です。全角数字や全角マイナス（−）"
        "などは貼り付けても無視されます。"
    ),
    "sidebar.bounds.levels.help": (
        "カンマ区切りで入力します（discrete は 0, 1, 3 のような昇順の数値、"
        'categorical は low, high のようなラベル）。カンマ・"・前後の空白を'
        '含むラベルは " で囲み、ラベル内の " は "" と書きます（例: "a, b", '
        '"12"" pipe"）。JSON 配列は使えません。'
    ),
    "sidebar.bounds.fill": "表の一括入力・読み込み・保存",
    "sidebar.bounds.fill.n_dim": "次元数",
    "sidebar.bounds.fill.lower": "下限",
    "sidebar.bounds.fill.upper": "上限",
    "sidebar.bounds.fill.button": "表に入力",
    "sidebar.bounds.upload": "探索空間または結果（JSON）を読み込む",
    "sidebar.bounds.upload.help": (
        "optiseed で保存した探索空間（JSON）ファイル、"
        '{{"bounds": [[0, 1], [-5, 5]], "names": ["a", "b"]}} のように'
        "手書きしたファイル、または optiseed で保存した結果（JSON）ファイルです。"
    ),
    "sidebar.bounds.download": "探索空間（JSON）をダウンロード",
    "sidebar.bounds.download.help": (
        "表を探索空間（JSON）ファイルとして保存します（optiseed.load_space や"
        "上の読み込み欄で読み戻せます）。表が有効なときに使えます。"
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
        "制約が必要な場合は、「制約・候補から選択」タブで制約を満たす範囲に"
        "点を生成できます。"
    ),
    "common.invalid_bounds": "先にサイドバーのパラメータを修正してください。",
    "common.no_candidates": (
        "先に候補点のファイル（CSV または結果 JSON）をアップロードしてください。"
    ),
    "common.method": "手法",
    "common.config": "手法の設定",
    "common.effective_seed": "使用したシード: `{seed}`",
    "common.config_repr": "手法の設定: `{config}`",
    "common.quality": "品質",
    # Method config widgets.
    "config.auto": "自動",
    "config.auto.help": "点の数と次元数から swap_iterations を自動で決めます。",
    "config.sobol.scramble.help": (
        "一様な分布を保ったまま Sobol' 列をランダム化します。"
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
        "生成する点 1 つあたりに用意するランダムな候補点の数です。"
        "大きくすると点の間隔が広がることがありますが、計算時間が増えます。"
    ),
    "config.best-candidate.candidates_per_point.help": (
        "新しい点 1 つあたりに試す候補点の倍率です。"
        "大きくすると点の間隔が改善することがありますが、点の数が多いと時間がかかります。"
    ),
    "config.maxpro.swap_iterations.help": (
        "ステージ 1 の座標入れ替えの回数です。"
        "「自動」をオンのままにすると、問題の規模に応じて自動で決まります。"
    ),
    "config.maxpro.continuous.help": (
        "ステージ 1 の後に L-BFGS-B による連続最適化を実行します。"
        "オフにすると点の数が多いときに高速化できます。"
    ),
    "config.maxpro.max_iterations.help": (
        "連続最適化を有効にしたときの L-BFGS-B の最大反復回数です。"
    ),
    # MaxPro runtime warning.
    "runtime.maxpro_warning": (
        "この設定の MaxPro には{duration}かかる可能性があります（大まかな見積もりで、"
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
    "generate.download_json": "結果（JSON）をダウンロード",
    "generate.download_csv": "点データ（CSV）をダウンロード",
    # Distribution plots.
    "plot.distribution": "分布",
    "plot.coordinates": "座標",
    "plot.coordinates.real": "元の値",
    "plot.coordinates.unit_cube": "0〜1 に正規化",
    "plot.dimensions": "次元",
    "plot.bins.one_per_point": (
        "範囲を点の数と同じ {bins} 個の等幅ビンに分割します"
        "（Latin hypercube では各ビンに 1 点ずつ入ります）"
    ),
    "plot.bins.strata": (
        "範囲を {bins} 個の等幅ビンに分割しています。下の表は {n_samples} 個の"
        "等幅の区間を正確に数えます"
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
        "カテゴリ・真偽値の次元は水準を宣言順に表示します。対角のグラフは水準ごとの"
        "点の数を数え、区間の埋まり具合の表には含めません。"
    ),
    "plot.strata": "**区間の埋まり具合（{n_samples} 個の等幅の区間）**",
    "plot.no_dimensions": "プロットする次元を 1 つ以上選んでください。",
    "plot.nearest_neighbor": "**最も近い点までの距離**",
    "plot.nearest_neighbor.caption": (
        "各点から最も近い点までの距離（0〜1 に正規化した座標）です。0 に近い値が"
        "多いと点が偏って集まっています。大きな空白がないかは品質レポートの "
        "`covering_radius` で確認してください。"
    ),
    "plot.nearest_neighbor.caption.mixed": (
        "各点から最も近い点までの距離です（数値の差は範囲に対する比、カテゴリ・"
        "真偽値の違いは 1 として計算します）。0 に近い値が多いと点が偏って"
        "集まっています。大きな空白がないかは `covering_radius` で確認してください。"
    ),
    # Chart axis, legend and tooltip titles.
    "chart.count": "度数",
    "chart.points": "点",
    "chart.from": "始点",
    "chart.to": "終点",
    "chart.role": "種別",
    "chart.nearest_neighbor": "最も近い点までの距離（0〜1 に正規化）",
    "chart.nearest_neighbor.mixed": "最も近い点までの距離（正規化）",
    # Legend and tooltip labels of the point roles (charts.*_ROLE).
    "chart.role.design": "生成した点",
    "chart.role.existing": "既存の点",
    "chart.role.new": "新しい点",
    "chart.role.selected": "選択した点",
    "chart.role.candidate": "候補点",
    # Display column headers of the result tables (not of downloaded files).
    "table.metric": "指標",
    "table.value": "値",
    # Metrics that are not defined for the kinds of a space.
    "metrics.not_applicable": "対象外",
    "metrics.not_applicable.kinds": (
        "対象外: {metrics} は、すべての次元が連続値の探索空間でのみ定義されます。"
    ),
    "metrics.not_applicable.columns": (
        "対象外: {metrics} には、数値のパラメータとカテゴリ・真偽値の"
        "パラメータの両方が必要です。"
    ),
    "metrics.not_applicable.region": (
        "対象外: {metrics} は点を探索空間全体と比べる指標のため、制約を満たす"
        "範囲の中や候補点に対して品質を測る場合は表示しません。"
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
    "table.strata": "区間の数",
    "table.one_point": "1 点の区間",
    "table.empty": "空の区間",
    "table.several_points": "複数点の区間",
    "table.with_role": "{role}を含む区間",
    # Manual links.
    "docs.manual": "マニュアル",
    "docs.not_built": (
        "マニュアルはまだビルドされていません。リポジトリのルートでビルドし、"
        "optiseed-gui を再起動してください:"
    ),
    "docs.about_method": "{method} について",
    "docs.topic.home": "ホーム",
    "docs.topic.getting_started": "はじめに",
    "docs.topic.gui": "GUI",
    "docs.topic.methods": "サンプリング手法",
    "docs.topic.choosing": "手法の選び方",
    "docs.topic.method": "手法: {method}",
    "docs.topic.metrics": "品質指標",
    "docs.topic.augment": "既存の点への点の追加",
    "docs.topic.constraints": "制約を満たす点の生成",
    "docs.topic.select": "候補点からの選択",
    "docs.topic.reproducibility": "再現性",
    "docs.topic.api": "Python API（英語）",
    # Shared result captions.
    "common.scatter_shapes": "散布図では既存の点を白抜きの四角で表示します。",
    "common.load_space": "{name} の探索空間をサイドバーに読み込む",
    # Existing-points input (Add points and Constraints & Select tabs).
    "points.upload": "点データ（CSV）または結果（JSON）を読み込む",
    "points.upload.help": (
        "ヘッダー行がサイドバーのパラメータ名と一致する点データ（CSV）、または"
        "サイドバーと同じ探索空間で optiseed が保存した結果（JSON）です。"
        "読み込むと下の表を置き換えます。"
    ),
    "points.fix_bounds.pending": (
        "{name} を読み込んで既存の点を入力するには、サイドバーのパラメータを"
        "修正してください。"
    ),
    "points.fix_bounds": (
        "既存の点を入力するには、サイドバーのパラメータを修正してください。"
    ),
    "points.mismatch.hint": (
        "既存の点はサイドバーの探索空間に属している必要があります。ファイルの"
        "探索空間をサイドバーに読み込むか、サイドバーでパラメータを編集してください。"
    ),
    "points.column_mismatch": (
        "既存の点は {n_columns} 列ですが、サイドバーの探索空間は {n_dim} 次元です。"
        "探索空間を元に戻すか、既存の点をクリアしてください。"
    ),
    "points.clear_all": "既存の点をクリア",
    "points.clear": "クリア",
    "points.count": "既存の点 {n} 点。",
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
        "選んだ手法それぞれで、サイドバーの共通設定を使って点を生成し、"
        "品質指標を比較します。"
    ),
    "compare.methods": "手法",
    "compare.config": "手法の設定: {method}",
    "compare.repeats": "試行回数",
    "compare.repeats.help": (
        "各手法をこの数のシードで実行し、品質指標を平均します。"
        "1 回目はサイドバーのシードを使い、残りはそこから派生したシードを"
        "すべての手法で共通に使います。"
    ),
    "compare.button": "比較",
    "compare.progress": (
        "{method} で生成しています（{count} 件中 {step} 件目{repeat}）..."
    ),
    "compare.progress.repeat": "、{repeats} 回中 {repeat} 回目",
    "compare.spinner": "手法を比較しています...",
    "compare.empty": "手法を選んで「比較」を押してください。",
    "compare.stale": (
        "入力が変更されました。現在の入力で手法を比較するには「比較」を押してください。"
    ),
    "compare.subheader": "{n_samples} 点、{n_methods} 手法{repeats}",
    "compare.subheader.repeats": "、{n_repeats} 回試行",
    "compare.seed_drawn": "（自動で選ばれ、すべての手法で共通）",
    "compare.repeat_seed": "2 回目のシード（派生）: {seeds}",
    "compare.repeat_seeds": "2〜{n_repeats} 回目のシード（派生）: {seeds}",
    "compare.focus": "重視する指標",
    "compare.focus.help": (
        "順位付けに使う品質指標を選びます。パレート（✓）は、選んだすべての指標で"
        "同等以上で、少なくとも 1 つで上回るほかの手法がないことを示します。"
        "平均順位は選んだ指標での順位の平均です（1 が最良）。"
    ),
    "compare.focus.all": "すべての指標",
    "compare.focus.coverage": "被覆",
    "compare.focus.projection": "射影",
    "compare.focus.uniformity": "一様性",
    "compare.legend": (
        "↓ は小さいほど良く、↑ は大きいほど良い指標です。{spread}{best} は"
        "各指標の最良値を示し、`None` は未定義を表します。実行時間は参考値です。"
    ),
    "compare.spread": "値は {n_repeats} 回の試行の平均 ± 標準偏差です。",
    "compare.partial": ("1 回以上の試行で未定義だったため未定義: {items}。"),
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
        "グラフには 1 回目の試行（シード {seed}）で生成した点を表示しています。"
    ),
    "compare.histograms": "手法ごとの、範囲全体での {name} のヒストグラムです。",
    "compare.x_axis": "x 軸",
    "compare.y_axis": "y 軸",
    "compare.shown_points": (
        "応答性のため、散布図には各手法 {total} 点のうち {shown} 点を表示して"
        "います。品質指標はすべての点を使います。"
    ),
    "compare.downloads": "ダウンロード",
    "compare.downloads.caption": (
        "品質指標（CSV）は手法と試行ごとに 1 行、サマリー（CSV）は平均・標準偏差"
        "・評価です。結果（JSON）と点データ（CSV）（ZIP にも含まれます）は "
        "1 回目の試行（シード {seed}）のものです。"
    ),
    "compare.download.metrics": "品質指標（CSV）",
    "compare.download.summary": "サマリー（CSV）",
    "compare.download.zip": "すべて（ZIP）",
    "compare.download.design": "{method} の結果（JSON）",
    "compare.download.points": "{method} の点データ（CSV）",
    # Add points tab.
    "augment.caption": (
        "既存の点を変えずに、その周りに空間充填性の高い新しい点を追加します。"
        "サイドバーのパラメータとシードを使います。"
    ),
    "augment.existing": "**既存の点**",
    "augment.n_new": "新しい点の数",
    "augment.method.help": (
        "Sobol' と Latin hypercube（LHS）は全体の構造に依存するため、"
        "任意の既存の点の周りに点を追加する用途には使えません。"
    ),
    "augment.button": "追加",
    "augment.spinner": "点を追加しています...",
    "augment.empty": "既存の点を入力して「追加」を押してください。",
    "augment.stale": (
        "入力が変更されました。現在の入力で点を追加するには「追加」を押してください。"
    ),
    "augment.subheader": (
        "{n_samples} 点: 既存の点 {n_existing} + 新しい点 {n_new}（{method}）"
    ),
    "augment.colors": (
        "色: 既存の点は青、新しい点は赤です。ヒストグラムの棒は種別ごとに"
        "積み上げています。"
    ),
    "augment.quality": "既存の点と新しい点を合わせた全体の品質です。",
    "augment.download.json": "結果（JSON）をダウンロード",
    "augment.download.all": "すべての点をダウンロード（CSV）",
    "augment.download.new": "新しい点をダウンロード（CSV）",
    # Constraints & Select tab.
    "select.caption": (
        "サイドバーの探索空間で生成した候補点（制約は任意）またはアップロード"
        "したファイルから、空間充填性の高い点を選びます。点の数は下の欄で指定します。"
    ),
    "select.docs": "選択について",
    "select.source": "候補点",
    "select.source.help": (
        "探索空間内に生成: サイドバーの探索空間で制約を満たす候補点を生成します。"
        "アップロード: 点データ（CSV）または結果（JSON）から候補点を読み込みます"
        "（生成に切り替えるとアップロードしたファイルは消去されます）。"
    ),
    "select.source.generate": "探索空間内に生成",
    "select.source.upload": "CSV または JSON をアップロード",
    "select.constraints": "制約（任意）",
    "select.constraints.help": (
        "1 行に 1 条件を入力します（すべてを満たす必要があります）。パラメータは"
        "サイドバーの名前（空白や記号を含む場合は `` `temperature [K]` `` のように"
        "バッククォートで囲みます）か `x[0]`、`x[1]`、... で書きます。"
        "演算子: `+`, `-`, `*`, `/`, `**`, `<`, `<=`, `>`, `>=`"
        "（`0 <= a - b <= 3` のような連鎖も可）, `and`, `or`, `not`, `()`。"
        "関数: `abs`, `sqrt`, `exp`, `log`, `sin`, `cos`, `tan`, `min`, `max`。"
        "定数: `pi`, `e`。`#` 以降はコメントです。"
        "`a + b + c == 1` のような数値パラメータの線形の等式は、単独の行に"
        "書きます。等式はごくわずかな誤差を許して判定します。許容する誤差を"
        "広げるには `0.999 <= a + b + c <= 1.001` のように書きます。"
    ),
    "select.constraints.caption": (
        "1 行に 1 条件です（すべてを満たす必要があります）。例: "
        "`a + 10*b <= 100`、`0 <= a - b <= 3`、`a + b + c == 1`。空白を含む名前は"
        "バッククォートで囲み、`#` 以降はコメントです。詳しい文法は `?` で"
        "確認できます。"
    ),
    "select.constraints.placeholder": "1 行に 1 条件。すべての行を満たす必要があります",
    "select.unconstrained_hint": (
        "制約がない場合は、「生成」タブ（既存の点がある場合は「点の追加」タブ）が"
        "適しています。候補プールに縛られず空間全体から配置でき、maxpro では"
        "新しい点をまとめて最適化できます。"
    ),
    "select.constraints.docs": "制約の文法",
    "select.candidates.upload": "候補点（CSV）または結果（JSON）を読み込む",
    "select.candidates.upload.help": (
        "ヘッダー行がサイドバーのパラメータ名と一致する点データ（CSV）、または"
        "サイドバーと同じ探索空間で optiseed が保存した結果（JSON）です。"
        "各行が候補点で、0 から順に番号が付きます。"
    ),
    "select.candidates.fix_bounds": (
        "{name} の候補点を読み込むには、サイドバーのパラメータを修正してください。"
    ),
    "select.candidates.count": "{name} から候補点 {n} 個。",
    "select.candidates.mismatch.hint": (
        "候補点はサイドバーの探索空間に属している必要があります。ファイルの探索空間を"
        "サイドバーに読み込むか、サイドバーでパラメータを編集してください。"
    ),
    "select.existing": "**既存の点**（任意）",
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
        "候補プール: サイドバーのシードで生成する候補点 {n} 個（空欄の場合は"
        "「選択」のたびに新しいシード）。"
    ),
    "select.budget": "探索の上限",
    "select.budget.hint": (
        "このタブでは、「探索の上限」の「試す点の最大数」を増やすか、"
        "「選択する点の数」または「選択する点 1 つあたりの候補点の数」を"
        "減らすか、制約を緩めてください。"
    ),
    "select.max_candidates": "試す点の最大数",
    "select.max_candidates.help": (
        "生成をあきらめるまでに試す候補点の最大数です。制約を満たす範囲が"
        "探索空間のごく一部しかない場合は増やしてください。サンプリング方法が"
        "「自動」の場合は、2 つの方法がそれぞれこの数まで点を試すことがあります。"
    ),
    "select.sampler": "サンプリング方法",
    "select.sampler.auto": "自動",
    "select.sampler.rejection": "ランダムな点を試す（rejection）",
    "select.sampler.hit-and-run": "制約の内側を移動する（hit-and-run）",
    "select.sampler.help": (
        "制約がある場合にだけ使います。**自動** はまずランダムな点を試し、"
        "制約を満たす点が少なすぎる場合は、線形の制約の内側を移動する点の列に"
        "切り替えます。**ランダムな点を試す** は切り替えません。"
        "**制約の内側を移動する** は常に点の列を使います。点の列を使うには、"
        "すべてのパラメータが `continuous`（線形スケール）である必要があります。"
        "`continuous-log` などほかの種類には対応しておらず、その場合 **自動** は"
        "ランダムな点を試すだけです。`continuous` か `continuous-log` の"
        "パラメータを含む線形の等式には必ず点の列が必要なため、すべての"
        "パラメータを `continuous` にしてください。このとき **自動** は最初から"
        "点の列を使い、**ランダムな点を試す** はエラーになります。"
    ),
    "select.criterion": "基準",
    "select.criterion.maximin": (
        "各点を、すべての既存の点と選択済みの点からできるだけ離れるように選びます。"
    ),
    "select.criterion.maxpro": (
        "どのパラメータの組み合わせで見ても点が広がるように選びます。"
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
    "select.subheader.existing": "、既存の点 {n_existing} 点を考慮",
    "select.pool.full": "探索空間全体で候補点を {n} 個生成しました（シード {seed}）。",
    "select.pool.rejection": (
        "ランダムな点を試して候補点を {n} 個生成しました（試した {n_evaluated} 点"
        "のうち {n_accepted} 点が制約を満たす、{percent}%、シード {seed}）。"
    ),
    "select.pool.hit-and-run": (
        "制約の内側を移動して候補点を {n} 個生成しました（hit-and-run、試した "
        "{n_evaluated} 点のうち {n_accepted} 点が制約を満たす、{percent}%、"
        "シード {seed}）。"
    ),
    "select.pool.both": (
        "ランダムな点を試し、制約を満たす点が少なすぎたため制約の内側を移動して"
        "候補点を {n} 個生成しました（hit-and-run、2 つの方法で試した "
        "{n_evaluated} 点のうち {n_accepted} 点が制約を満たす、{percent}%、"
        "シード {seed}）。"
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
    "select.colors.existing": "色: 既存の点は青、選択した点は赤です。",
    "select.colors.background": (
        "色: 選択した点は赤です。選択されなかった候補点は散布図に薄い灰色の"
        "点で表示します。ヒストグラム、区間、距離は選択した点だけを含みます。"
    ),
    "select.colors.background.existing": (
        "色: 既存の点は青、選択した点は赤です。選択されなかった候補点は散布図に"
        "薄い灰色の点で表示します。ヒストグラム、区間、距離は既存の点と選択した点"
        "だけを含みます。"
    ),
    "select.quality": "既存の点と選択した点を合わせた品質です。",
    "select.region.constraint": (
        "制約を満たす範囲の中で品質を測っています。被覆半径は、その範囲の中の"
        "空白だけを対象にします。"
    ),
    "select.region.candidates": (
        "候補点 {n} 個に対して品質を測っています。被覆半径は、各候補点から"
        "最も近い点までの距離の最大値（厳密な値）です。"
    ),
    "select.region.pool": (
        "制約を満たす範囲が探索空間に比べて小さすぎるため、通常の方法では"
        "被覆半径を測れません（`continuous` のパラメータの線形の等式では必ず"
        "こうなります）。代わりに、生成した候補点 {n} 個（すべて制約を"
        "満たします）に対して被覆半径を測っています。探索空間のうち制約を"
        "満たす割合は求められません。"
    ),
    "select.region.fraction": (
        "探索空間のおよそ {percent}% が制約を満たします（推定値）。"
    ),
    "select.region.infeasible": (
        "評価した {n} 点のうち {n_infeasible} 点が制約を満たしていません。"
        "選択した点は必ず制約を満たします。既存の点はそのまま使います。"
    ),
    "select.region.feasible": "評価したすべての点が制約を満たしています。",
    "select.quality.failed": (
        "品質レポートを計算できませんでした: {message} 上の選択結果はそのまま使えます。"
    ),
    "select.download.selected": "選択した点をダウンロード（CSV）",
    "select.download.indices": "選択した index をダウンロード（CSV）",
    "select.download.all": "既存の点と選択した点をダウンロード（CSV）",
    "select.download.pool": "候補プールをダウンロード（CSV）",
    "cli.help": (
        "使い方: optiseed-gui [--lang {{{languages}}}] [streamlit run のオプション]\n"
        "\n"
        "optiseed の GUI をブラウザで起動します。\n"
        "\n"
        "オプション:\n"
        "  --lang {{{languages}}}  ページの言語を英語（en）または日本語（ja）に\n"
        "                  します（{env} を設定します）。\n"
        "                  指定しない場合は、URL の ?lang=、{env}、\n"
        "                  ブラウザの言語（ja* なら日本語、それ以外は英語）\n"
        "                  の順に決まります。サイドバーの「Language / 言語」で\n"
        "                  いつでも切り替えられます。\n"
        "\n"
        "ほかのオプションはすべて `streamlit run` に渡されます。続いて\n"
        "streamlit run のヘルプ（英語）を表示します。\n"
    ),
}
"""Japanese text of every GUI message key."""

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
    # Sidebar.
    "sidebar.header": "設定",
    "sidebar.n_samples": "点の数",
    "sidebar.seed": "シード",
    "sidebar.seed.help": (
        "0 から 2^63 - 1 までの整数です。空欄にすると新しいシードを自動で選びます。"
    ),
    "sidebar.bounds": "範囲",
    "sidebar.bounds.help": (
        "範囲を表で編集するか、多数の次元を貼り付けるためにテキストで編集します。"
    ),
    "sidebar.bounds.mode.table": "表",
    "sidebar.bounds.mode.text": "テキスト",
    "sidebar.bounds.text": "範囲のテキスト",
    "sidebar.bounds.text.help": (
        "1 行に 1 次元を 'lower, upper' または 'name, lower, upper' の形式で"
        "入力します。名前はすべての行に付けるか、どの行にも付けないでください。"
    ),
    "sidebar.bounds.name.help": (
        "省略可能です。名前はすべての行に付けるか、どの行にも付けないでください。"
    ),
    "sidebar.bounds.fill": "表の一括入力・読み込み",
    "sidebar.bounds.fill.n_dim": "次元数",
    "sidebar.bounds.fill.lower": "下限",
    "sidebar.bounds.fill.upper": "上限",
    "sidebar.bounds.fill.button": "表に入力",
    "sidebar.bounds.upload": "探索空間または計画の JSON を読み込む",
    "sidebar.bounds.upload.help": (
        '{{"bounds": [[0, 1], [-5, 5]], "names": ["a", "b"]}} のような探索空間'
        "ファイル（コマンドラインの --space と同じ形式）、または optiseed で"
        "保存した計画の JSON です。"
    ),
    "sidebar.bounds.loaded": "{name} から {n_dim} 次元を読み込みました。",
    # Shared hints and errors.
    "common.error": "エラー: {message}",
    "common.constrained_hint": (
        "制約が必要な場合は、「選択」タブで制約領域の中に点を生成できます。"
    ),
    "common.invalid_bounds": "先にサイドバーの範囲を修正してください。",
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
        "範囲を {bins} 個の等幅ビンに分割し、1 点に 1 ビンです"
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
    "plot.strata": "**層被覆（{n_samples} 個の等間隔の層）**",
    "plot.no_dimensions": "プロットする次元を 1 つ以上選んでください。",
    "plot.nearest_neighbor": "**最近傍距離**",
    "plot.nearest_neighbor.caption": (
        "各点から最も近い点までの、単位超立方体での距離です。0 に向かう裾は"
        "点が集中していることを示します。空いた領域は品質レポートの "
        "`covering_radius` で確認してください。"
    ),
    # Chart axis, legend and tooltip titles.
    "chart.count": "度数",
    "chart.points": "点",
    "chart.from": "始点",
    "chart.to": "終点",
    "chart.role": "役割",
    "chart.nearest_neighbor": "最近傍距離（単位超立方体）",
    # Option labels of other tabs (their text is translated separately).
    "select.source.generate": "探索空間内に生成",
    "select.source.upload": "CSV または JSON をアップロード",
    "compare.focus.all": "すべての指標",
    "compare.focus.coverage": "被覆",
    "compare.focus.projection": "射影",
    "compare.focus.uniformity": "一様性",
}
"""Japanese text of every GUI message key."""

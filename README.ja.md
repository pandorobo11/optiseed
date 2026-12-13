# optiseed

English: [README.md](README.md)

ベイズ最適化、CMA-ES、遺伝的アルゴリズムなどの最適化アルゴリズムのための空間充填初期計画（シード）を生成するライブラリです。

- 5 つのサンプリング手法: Sobol' 列、ラテン超方格（任意の `random-cd` 最適化付き）、貪欲最遠点法（GFP）、Best Candidate、MaxPro。
- 追加配置: 既存の点集合を変えずに、その周囲へ空間充填性の高い点を追加配置できます（`gfp`、`best-candidate`、`maxpro`）。
- 制約付き計画: 制約式や Python 関数で定義した領域内に実行可能候補点を生成し（`feasible_candidates`、`parse_constraint`）、そこから空間充填性の高い点を選択できます（`select`）。
- 候補点からの選択: 制約領域の実行可能点、離散格子、実験候補リストなど、任意の有限候補プールから maximin または MaxPro 基準で空間充填性の高い点を選択できます（既存点の周囲への選択にも対応）。決定論的でシードは不要です。
- 品質指標: 中心化乖離度、最小ペアワイズ距離、被覆半径（充填距離）、2 次元射影最小距離、MaxPro 基準。
- 再現性: すべての計画は手法・設定・実効シード・パッケージバージョンを JSON に記録し、点集合は CSV として保存できます。
- 1 つの API 上に 3 つのインターフェース: Python（`optiseed.api`、`optiseed` から再エクスポート）、CLI（`optiseed`）、およびオプションの Streamlit GUI（`optiseed-gui`）。

## インストール

Python 3.12 以降が必要です。実行時の依存関係は `numpy` と `scipy` のみです。

optiseed は PyPI ではなく GitHub Releases で配布しています。[リリース](../../releases)に添付された wheel をインストールしてください。

```console
pip install optiseed-0.1.0-py3-none-any.whl
pip install "optiseed-0.1.0-py3-none-any.whl[gui]"   # with the optional Streamlit GUI
```

## Python クイックスタート

```python
import optiseed

space = optiseed.Space([[0.0, 10.0], [-5.0, 5.0]], ("width", "angle"))
design = optiseed.sample(16, space, "lhs", seed=42)
print(design.points.shape)  # (16, 2)

report = optiseed.evaluate(design)
print(report.centered_discrepancy, report.min_distance, report.covering_radius)

# Configure a method; omitted fields keep their defaults.
config = optiseed.make_config("maxpro", swap_iterations=200)
maxpro = optiseed.sample(8, space, "maxpro", config=config, seed=0)

# Without a seed, a fresh one is drawn and recorded in the design.
fresh = optiseed.sample(16, space, "sobol")
again = optiseed.sample(16, space, "sobol", seed=fresh.seed)
assert again == fresh

# Save and load the full design (JSON), points (CSV), and search space (JSON).
optiseed.save_design(design, "design.json")
optiseed.save_points(design.points, "points.csv", space=space)
optiseed.save_space(space, "space.json")
assert optiseed.load_design("design.json") == design
assert optiseed.load_space("space.json") == space
points = optiseed.load_points("points.csv", space=space)
print(optiseed.evaluate_points(points, space=space).maxpro_criterion)

# Add 8 points around existing ones (here the loaded CSV points).
augmented = optiseed.augment(points, 8, space, "maxpro", seed=1)
print(augmented.n_existing, augmented.n_samples)  # 16 24

# Constrained design: generate feasible candidates, then select space-filling points.
pool = optiseed.feasible_candidates(space, "width + angle <= 8", 40, seed=0)
selection = optiseed.select(pool.points, 4, space=space)
print(selection.indices.shape, selection.points.shape)  # (4,) (4, 2)

# Select more points around ones already chosen.
more = optiseed.select(pool.points, 4, space=space, existing=selection.points)
print(more.n_existing, more.points.shape)  # 4 (4, 2)
```

記録された手法・設定・シード・点数から計画を再生成すると、同じ optiseed、NumPy、SciPy のバージョンおよび環境下で同一の点集合が得られます。追加配置された計画を再生成する場合は、保存済み計画に含まれる元の既存点（`design.points[:design.n_existing]`）も渡してください。保存した JSON および CSV ファイルは、どの環境でもビット単位で同一の座標を復元します。

## コマンドライン

探索空間は、`--bounds` でインライン指定する（`[lower, upper]` のペアの JSON リスト。次元名は既定で `x0`、`x1`、...）か、`--space FILE` で範囲と任意の次元名を記述した JSON ファイルを渡します。以下の例では次の `space.json` を使用します。

```json
{"bounds": [[0, 1], [-5, 5]], "names": ["width", "angle"]}
```

```console
$ optiseed methods
sobol
lhs
gfp
best-candidate
maxpro
$ optiseed sample --method lhs --n 20 --bounds '[[0, 1], [-5, 5]]' --seed 42 --out design.json
wrote 20 points (lhs, n_dim=2, seed=42) to design.json
$ optiseed sample --method gfp --n 20 --space space.json --config '{"candidate_ratio": 20}' --out points.csv
$ optiseed evaluate design.json
$ optiseed evaluate points.csv --space space.json
$ optiseed augment --existing points.csv --space space.json --method gfp --n 10 --out augmented.json
$ optiseed select points.csv --space space.json --n 5 --criterion maxpro --out selected.csv --indices-out indices.csv
```

CSV ファイルは、ヘッダー行が探索空間の次元名と一致している必要があるため、書き出し時と同じ探索空間に対して評価します。既存の CSV 点を保持したまま `--n` 個の新しい点を追加する `augment --existing` や、選択した候補点を `--out`、その 0 始まりの行番号を `--indices-out` に書き出す `select` でも同様です（どちらも CSV ファイルで、異なるパスを指定する必要があります）。`sample` と `augment` では、`--out` の拡張子が `.json` の場合は計画全体を、`.csv` の場合は点集合のみを書き出します。終了ステータスは、成功時が 0、無効な入力値や読み込み不能ファイルの場合が 1、使用方法の誤りが 2 です。

## GUI

```console
optiseed-gui   # needs the gui extra (see Installation)
```

サイドバーで点の数・範囲・シードを設定し、4 つのタブから目的に応じて操作できます。

- **生成**（Generate）: 単一の手法でサンプリングし、点集合・品質レポート・実効シードを確認して、計画 JSON または点集合 CSV をダウンロードします。
- **手法の比較**（Compare methods）: 同じ入力と共通のシードで複数の手法をサンプリングし、品質指標・実行時間・プロットを並べて比較します。
- **追加配置**（Augment）: 既存点（点の CSV または計画 JSON のアップロード、あるいは表への直接入力）の周囲に新しい点を追加配置し、既存点と新しい点を色分けして表示します。統合された計画全体または新しい点のみをダウンロードできます。
- **選択**（Select）: 探索空間内に生成した候補点、またはファイルからアップロードした候補点から空間充填性の高い点を選択します。`temperature + 10 * pressure <= 100` のような制約によるフィルタリングや既存点の考慮にも対応しており、選択した点と候補点の index をダウンロードできます。

![「生成」タブ: サイドバーの範囲の表と、30 点の MaxPro 計画および散布図行列](docs/_static/gui/generate.ja.png)

<details>
<summary>「選択」タブ</summary>

![「選択」タブ: 制約領域内に生成した 150 個の候補点（薄い灰色の点）から maximin で選択した 15 点](docs/_static/gui/select.ja.png)

</details>

すべてのタブの詳細はマニュアルの [GUI ページ](docs/gui.rst)を参照してください。

## 手法

| 手法 | 識別子 | 概要 |
|---|---|---|
| Sobol' 列 | `sobol` | 低乖離度列（任意のスクランブリング付き）。点数 `n` が 2 のべき乗のときに最も均等になります。 |
| ラテン超方格 | `lhs` | 各次元の等幅な区間に 1 点ずつ配置します。任意で `random-cd` による乖離度最適化が可能です。 |
| GFP（貪欲最遠点法） | `gfp` | `candidate_ratio * n` 個の一様ランダム候補点から最遠点優先で選択します。 |
| Best Candidate | `best-candidate` | Mitchell のアルゴリズム。`k` 番目の点について `candidates_per_point * (k - 1)` 個の新たな候補点から最良の点を選びます。 |
| MaxPro | `maxpro` | ラテン超方格のアニーリングと L-BFGS-B による連続最適化で最大射影基準（Joseph, Gul & Ba, 2015）を最小化します。 |

## 品質指標

すべての品質指標は、単位超立方体へ写像した点集合に対して計算されます。

| 指標 | 良否 | 説明 |
|---|---|---|
| `centered_discrepancy` | 小さいほど良い | SciPy の二乗中心化 L2 乖離度。値のスケールは次元数に依存します。 |
| `min_distance` | 大きいほど良い | 任意の 2 点間の最小ユークリッド距離。 |
| `covering_radius` | 小さいほど良い | 単位超立方体内の任意の点から最も近い計画点までの最大距離（充填距離）。決定論的な下界推定値であり、高次元では精度が低下することがあります。 |
| `projection_2d_min_distance` | 大きいほど良い | すべての 2 次元射影にわたる最小ペアワイズ距離。 |
| `maxpro_criterion` | 小さいほど良い | 総合的な射影品質。いずれかの次元で 2 点が同じ座標値を持つ場合は `inf` になります。 |

## ドキュメント

`docs/` 以下の Sphinx マニュアルでは、使い方、参考文献付きの各手法解説、CLI、GUI、再現性、および API リファレンスを解説しています。英語版と日本語版のマニュアルは次のコマンドでビルドできます。

```console
scripts/build-docs.sh
```

## 開発

```console
uv sync --all-groups --all-extras --locked
scripts/check.sh
```

詳しい開発ワークフローは [`DEVELOPMENT.md`](DEVELOPMENT.md) を参照してください。

## ライセンス

MIT

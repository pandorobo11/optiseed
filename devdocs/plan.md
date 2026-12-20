# Optiseed リブート計画

旧実装（`src/`、`examples/`、`uv.lock`）を破棄し、numpy / scipy だけに依存する小さなシード点生成ライブラリとして作り直す。
リポジトリ設定は `/Users/satoshi/work/code/aerophysics`、公開 API の層構成は `/Users/satoshi/work/code/cadmetrics/src/cadmetrics/api.py` を手本にする。

## 1. モジュール構成

```
src/optiseed/
  __init__.py          # __version__ と api の再エクスポートのみ
  py.typed
  api.py               # 公開窓口。データ型を core から再エクスポートし、公開関数を定義する
  core/
    space.py           # Space: bounds・names の検証、単位立方体との相互変換
    config.py          # Method と5手法の Config dataclass、候補選択の SelectConfig
    design.py          # Design と QualityReport
    selection.py       # Selection（select の結果: 候補の添字と点）
    rng.py             # seed の検証・解決（None → 実効 seed）、Generator の生成
    validation.py      # 点群・正整数・seed などの共通検証
  strategies/
    registry.py        # 手法名 → (Config 型, 既定 Config, 生成関数) の一元管理
    sobol.py  lhs.py  gfp.py  best_candidate.py  maxpro.py
    _greedy.py         # 固定点つき farthest-first と MaxPro 逐次選択（gfp・augment・select で共有）
    _linprog.py        # 線形計画を、終了しない 1 本のスレッドで解く（hit-and-run と範囲の縮小で共有）
    select.py          # 候補集合からの選択（重複除去、離散因子の判定、_greedy の呼び出し）
  metrics/
    discrepancy.py     # 中心化食い違い量（scipy.stats.qmc.discrepancy, method="CD"）
    distance.py        # 最小点間距離
    projection.py      # 低次元（2次元）射影の最小点間距離
    maxpro.py          # MaxPro 基準（原論文の正規化式）
    covering.py        # 被覆半径（fill distance）の推定（固定プローブ点と最近傍探索）
  io/
    json_io.py         # Design と Space の JSON 読み書き
    csv_io.py          # 点群の CSV 読み書き
  gui/
    __init__.py        # console script `optiseed-gui` の main。streamlit は関数内で import
    app.py             # Streamlit 画面（カバレッジ計測から除外）
    state.py           # ウィジェット値 → api 呼び出し引数への変換（テスト対象）
    launcher.py        # 描画済みマニュアルの探索とローカル HTTP 配信（標準ライブラリのみ）
    documentation.py   # マニュアルのトピック表・URL 検証・リンク表示
    charts.py          # 結果表示用の Vega-Lite 仕様（純関数）
    comparison.py      # 手法比較: 共通 seed・結果キャッシュ・指標の向きと最良値（テスト対象）
    runtime.py         # MaxPro の概算実行時間と遅い実行の警告文（純関数、テスト対象）
  _docs/               # wheel にのみ存在: hatch_build.py が生成した Sphinx HTML
```

すべてのサブパッケージ（`core/`、`strategies/`、`metrics/`、`io/`、`gui/`）に `__init__.py` を置く（namespace package にはしない）。上の図では `gui/` 以外の `__init__.py` を省略している。

### 層の依存規則

公開データ型（`Space`、`Method`、各 Config、`Design`、`QualityReport`）は `core/` に定義し、`api.py` はそれを再エクスポートする（cadmetrics の `api.py` が下位モジュールの型を import して公開しているのと同じ形）。これにより、下位の層が `api.py` を import する必要がなくなり、循環 import も起きない。

| 層 | パッケージ内で import してよいもの |
|---|---|
| `core/` | `core/` のみ |
| `metrics/` | `core/`、`metrics/`（射影の最小距離が `distance.py` の最近傍計算を再利用するため） |
| `strategies/` | `core/`、`metrics/`（MaxPro が `metrics/maxpro.py` の基準計算を再利用するため） |
| `io/` | `core/` |
| `api.py` | `core/`、`metrics/`、`strategies/`、`io/` |
| `gui/` | `optiseed.api` と `optiseed.gui.*`（GUI 内部どうしの依存は許可する） |

- GUI がライブラリ本体を使うときは、必ず `optiseed.api` を通す。GUI 内部で `app.py` が `state.py` を使うことは、ライブラリ本体への依存ではないので許可する。
- 2026-12-15: コマンドラインツール（`cli.py`、console script `optiseed`）は 0.2.0 で廃止した。GUI（`optiseed-gui`）と Python API（`optiseed.api`）だけを提供する。
- 検査方法: `tests/test_architecture.py` で標準ライブラリの `ast` を使って `src/optiseed` 配下を走査し、各モジュールの絶対 import と相対 import（相対 import は絶対名に解決してから判定）が上の表に従うことをテストする。Ruff の `banned-api`（`TID251`）は、指定された `select`（`TID` を含まない）を変えずに済ませるため使わない。
- 同じテストで、`src/optiseed` 配下に `pandas` の import がないことも検査する（Streamlit の推移依存として pandas が環境に入ることは許容し、環境に pandas が存在しないことはテストしない）。

## 2. 公開 API

`api.py` は cadmetrics の `api.py` と同じく、`core/` の公開データ型を再エクスポートし、公開関数で入力を整えてから内部モジュールに委譲する。以下のデータ型の定義場所は、`Method` と各 Config が `core/config.py`、`Space` が `core/space.py`、`Design` と `QualityReport` が `core/design.py`。
引数は位置引数の後をキーワード専用（`*`）とする。

### 手法名と設定

```python
from dataclasses import dataclass, field
from typing import Literal

Method = Literal["sobol", "lhs", "gfp", "best-candidate", "maxpro"]

@dataclass(frozen=True)
class SobolConfig:
    scramble: bool = True

@dataclass(frozen=True)
class LHSConfig:
    # scipy.stats.qmc.LatinHypercube にそのまま渡す。None は最適化なし。
    optimization: Literal["random-cd"] | None = "random-cd"
    scramble: bool = True          # False なら各区間の中心に点を置く

@dataclass(frozen=True)
class GFPConfig:
    candidate_ratio: int = 10      # 候補数 = candidate_ratio * n_samples（ちょうど）

@dataclass(frozen=True)
class BestCandidateConfig:
    candidates_per_point: int = 10  # k 点目を選ぶときの候補数 = candidates_per_point * (k - 1)

@dataclass(frozen=True)
class MaxProConfig:
    swap_iterations: int = 1000     # 第1段階（LHS 上の要素交換による焼きなまし）の反復回数
    continuous: bool = True         # 第2段階（連続最適化）を行うか
    max_iterations: int = 200       # 第2段階の L-BFGS-B の最大反復回数

Config = SobolConfig | LHSConfig | GFPConfig | BestCandidateConfig | MaxProConfig
```

- 手法名・Config 型・既定 Config・生成関数の対応は `strategies/registry.py` に一元化し、`sample`、`Design.from_dict`、`list_methods`、GUI がすべてこれを使う。
- `Literal` は実行時に検証されないため、手法名と各 Config の値は registry と `core/validation.py` で検証する。整数の設定値は正の `int`（`bool` は拒否）でなければ `ValueError`。

### Space

`Space(bounds, names)` は全列を線形の連続変数とする。`Space.from_parameters` では
`Continuous(name, lower, upper, scale="linear")` の `scale` に `"linear"` または
`"log"` を指定できる。対数尺度では `0 < lower < upper` が必要で、
`u = (log(x) - log(lower)) / (log(upper) - log(lower))` と正規化し、
対数尺度の列では線形の正規化・逆変換を行わず、逆変換では両端を厳密に復元する。生成・選択・追加・品質評価（被覆半径の
評価点を含む）は混合空間でもこの座標を使う。境界検査、制約式、レコード、
CSV、JSON の点は元の単位で扱う。整数・離散変数には尺度を指定できない。

```python
@dataclass(frozen=True, eq=False)
class Space:
    bounds: npt.NDArray[np.float64]      # shape (n_dim, 2)、各行は (lower, upper)
    names: tuple[str, ...] = ()          # 空なら ("x0", "x1", ...) を自動生成

    @property
    def n_dim(self) -> int: ...
    def to_unit_cube(self, points: ArrayLike) -> npt.NDArray[np.float64]: ...
    def from_unit_cube(self, points: ArrayLike) -> npt.NDArray[np.float64]: ...
    def __eq__(self, other: object) -> bool: ...  # 尺度を含む parameters を順序どおり比較
```

`__post_init__` で次をまとめて検証し、違反は `ValueError`（例: `"expected bounds of shape (n_dim, 2), got (3,)"`）。

- `bounds` が2次元で shape が `(n_dim, 2)`、`n_dim >= 1`
- すべての値が有限（`inf` と `nan` を拒否）
- すべての次元で `lower < upper`
- `names` の個数が `n_dim` と一致し、重複・空文字がない

点群を受け取る関数（`to_unit_cube`、`evaluate_points` など）は、shape が `(n_samples, n_dim)`、値が有限、bounds の範囲内であることを `core/validation.py` で一度だけ検証する。各戦略で重複して検証しない。

### Design と QualityReport

```python
@dataclass(frozen=True, eq=False)
class Design:
    points: npt.NDArray[np.float64]   # shape (n_samples, n_dim)、実空間の座標
    space: Space
    method: Method
    config: Config
    seed: int                         # 実効 seed（0 <= seed < 2**63）
    versions: Mapping[str, str]       # {"optiseed": ..., "numpy": ..., "scipy": ...}。__post_init__ でコピーし MappingProxyType にする
    n_existing: int = 0               # augment に渡した既存点の数（points の先頭行）。sample では 0。正なら n_samples 未満で、method は augment 対応手法

    def to_dict(self) -> dict[str, Any]: ...
    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Design": ...

@dataclass(frozen=True)
class QualityReport:
    n_samples: int
    n_dim: int
    centered_discrepancy: float | None        # 全列が連続で領域指定がないときのみ SciPy の "CD"（平方の定義）
    min_distance: float | None                # n_samples < 2 なら None
    covering_radius: float                    # 被覆半径（fill distance）の推定値。固定プローブ点による真の値の下界。小さいほどよい
    projection_2d_min_distance: float | None  # 全2次元射影での最小点間距離の最小値。n_dim < 2 または n_samples < 2 なら None
    maxpro_criterion: float | None            # n_samples < 2 なら None。連続列の値が一致する点対があれば inf
    numeric_min_distance: float | None = None  # 数値列と名義列があり、2 点以上のときの数値列だけの最小距離
    n_infeasible: int | None = None            # constraint 指定時の制約違反行数
    region_fraction: float | None = None       # constraint 指定時の実行可能割合（頂点を除く）
```

- 配列の扱い: `Space` と `Design` は `__post_init__` で配列を `np.array(..., dtype=np.float64)` で自分用にコピーし、`setflags(write=False)` で読み取り専用にする。`frozen=True` だけでは要素の書き換えや、呼び出し側が持つ元の配列からの変更を防げないため。自動生成の `__eq__` は配列で例外になり得るので `eq=False` とし、`np.array_equal` を使う `__eq__` を明示的に定義する（ハッシュ不可のまま）。
- 距離は数値列（Continuous、Integer、Discrete）の差を宣言範囲の幅で正規化し、名義列（Categorical、Boolean）の差は一致なら 0、不一致なら 1 としてユークリッド距離を求める。

### 公開関数

```python
def sample(
    n_samples: int,
    space: Space,
    method: Method,
    *,
    config: Config | None = None,
    seed: int | None = None,
) -> Design: ...

def augment(
    existing: ArrayLike,              # (n_existing, n_dim)、n_existing >= 1、有限、bounds 内。重複可
    n_new: int,
    space: Space,
    method: Method,                   # "gfp" / "best-candidate" / "maxpro"。sobol と lhs は理由つきの ValueError
    *,
    config: Config | None = None,
    seed: int | None = None,
) -> Design: ...                      # points = vstack(existing, new)（既存行はビット単位で不変）、n_existing = len(existing)
def list_augment_methods() -> list[Method]: ...

def select(
    candidates: ArrayLike,            # (n_candidates, n_dim)、有限、bounds 内。重複可（先頭の行だけが選ばれ得る）
    n_samples: int,                   # 1 以上、既存点と異なる相異なる候補の数以下
    *,
    space: Space,
    existing: ArrayLike | None = None,  # 既に選んだ点。選択に影響するが返さない
    config: SelectConfig | None = None, # criterion: "maxpro"（既定）/ "maximin"
) -> Selection: ...                   # indices（選択順、読み取り専用 intp）、points（candidates[indices] の float64 コピー）、space、config、n_existing。乱数なし・seed なし。JSON 形式はない

Constraint = str | ConstraintExpression | Callable[[NDArray[np.float64]], NDArray[np.bool_]]
def evaluate(
    design: Design, *, constraint: Constraint | None = None,
    reference_points: ArrayLike | None = None,
) -> QualityReport: ...
def evaluate_points(
    points: ArrayLike, *, space: Space, constraint: Constraint | None = None,
    reference_points: ArrayLike | None = None,
) -> QualityReport: ...
def list_methods() -> list[Method]: ...

def save_design(design: Design, path: str | PathLike[str]) -> None: ...   # JSON
def load_design(path: str | PathLike[str]) -> Design: ...
def save_points(points: ArrayLike, path: str | PathLike[str], *, space: Space) -> None: ...  # CSV
def load_points(path: str | PathLike[str], *, space: Space) -> npt.NDArray[np.float64]: ...
def save_space(space: Space, path: str | PathLike[str]) -> None: ...      # JSON {"schema_version", "parameters"}
def load_space(path: str | PathLike[str]) -> Space: ...                   # save_space の形式と {"bounds", "names"}
```

- 評価時の `constraint` と `reference_points` は併用不可。`constraint` は `feasible_candidates` と同じ検証を行う（式は同じ空間に限定し、関数は読み取り専用の実値・コードから各行の真偽値を返す）。違反行も含む全評価点で距離と MaxPro を計算する。
- `config=None` なら、registry の既定 Config を使う。`config` の型が `method` と対応しなければ `ValueError`。
- `n_samples` は正の `int`（`bool` は拒否）。違反は `ValueError`。
- seed: `int`（`bool` は拒否）で `0 <= seed < 2**63`。範囲外は `ValueError`。`None` のときは `np.random.SeedSequence()` から 63 ビットの整数を1回だけ引いて実効 seed とし、以後のすべての乱数処理（scramble、候補生成、焼きなまし）をこの実効 seed から作った1つの `np.random.Generator`（PCG64）から導出する。`Design.seed` には実効 seed を記録する。
- 例外の方針: 不正な入力は `ValueError`。`gui` extra が入っていないなど実行環境の問題は `RuntimeError`（インストール方法を含むメッセージ）。MaxPro の連続最適化が収束しなくても例外にはせず、第1段階より基準値が改善した場合だけ結果を採用する。
- 外部の CSV を評価するときは `load_points` と `evaluate_points` を使う。CSV から、存在しない `method` や `seed` を持つ `Design` を作ることはしない。

### 制約付き候補生成（feasible_candidates）

`feasible_candidates(space, constraint, n_feasible, *, seed=None, config=None)` は、制約を満たす先頭の `n_feasible` 点を返す。文字列と解析済みの `ConstraintExpression` では、行ごとの条件を AND で結び、線形不等式から連続変数の探索範囲を絞る。全行の元の条件で採否を判定する。棄却法の範囲推定で線形計画の求解が一度でも失敗した場合は、全域から候補を生成する。ソルバーが実行不可能と判定した場合も探索を続け、候補が 1 点も条件を満たさないまま評価予算を使い切ったときだけ、境界内に解がない可能性を `ValueError` に追記する。コールバック、線形行がない式、余裕を加えると全域になる式では従来と同じ Sobol' 列を使う。有限空間だけなら従来どおり非復元抽出する。

数値の `==` は数値列を含むアフィン式どうしの比較を単独の行に 1 つだけ書ける。連鎖比較、論理演算内の等式、数値の `!=` は不可。列 j の両辺での相殺前の係数の絶対値の和を tⱼ とし、s = maxⱼ(tⱼ × (上限ⱼ − 下限ⱼ)) とする。述語と棄却法の範囲推定では左右の差の絶対値が 1e-6 × s 以下の帯を使い（連続列を含まない等式の述語では、隣の水準を通さないよう、整理後の各項の絶対値の和に対する丸め誤差だけを許す）、hit-and-run では 1e-9 × s を半幅とする帯を 2 本の不等式として歩く。大きなオフセットで帯がずれたり埋もれたりしないよう、等式の行と範囲の端を十進数のまま有理数で単位座標へ移し、一度だけ丸めてから半幅を加える。ほかの行の丸め誤差や、丸めた値どうしのずれがこの帯の幅を超えると、点が見つからずエラーになる。帯を広げて歩き直す処理は、組成比のような用途では使われないので入れない。連続列を含む等式の述語は、単位座標と同じ下限を原点として残差を計算し、大きなオフセットの丸め誤差が許容幅を超えないようにする。等式の行は、書かれた十進数のまま有理数で係数と定数に整理し、最後に一度だけ丸める。`1000.1-1000` のような定数で桁落ちが起きない。他の行の判定は変えない。許容幅を指定したい場合は不等式で書く。

差の連続列の係数が 1 つでも非零の等式があれば、全列が線形尺度の連続変数の場合に限り `auto` でも最初から hit-and-run を使う。棄却法の明示指定や対象外の空間ではエラー。被覆半径の評価ではこの等式を含む `constraint` を拒否し、候補点などを `reference_points` に渡す。整数・離散列だけの等式は通常どおり棄却法と制約付き評価を使える。

上記の連続列の等式がない場合、`FeasibleConfig.sampler` の既定値 `auto` は棄却法（`rejection`）を従来と同じ予算・乱数列で実行し、同じ述語で判定する。棄却法で必要数が集まる場合は固定シードでの候補プールが変わらない。予算を使い切って不足した場合だけ、採択済みの点を残して `hit-and-run` で補う。hit-and-run は全列が線形尺度の連続変数で、文字列または解析済みの式がある場合に使える。対象外では自動選択は棄却法のみ、明示指定はエラー。

`max_candidates` は各方式で検査する候補数の上限。自動切替時は合計で最大 2 倍になる。`FeasibleCandidates.sampler` は使用した方式（両方なら `both`）。`n_evaluated` は最後のバッチ全体を含む両方式の評価数、`n_accepted` は重複除去・打ち切り前の採択数。`feasible_fraction` はその比で、宣言した全域に占める体積率とは限らない。

### JSON（Design）

```json
{
  "schema_version": 2,
  "versions": {"optiseed": "0.1.0", "numpy": "2.3.4", "scipy": "1.16.2"},
  "method": "lhs",
  "config": {"optimization": "random-cd", "scramble": true},
  "seed": 42,
  "rng": "PCG64",
  "space": {"parameters": [
    {"kind": "continuous", "name": "x0", "lower": 0.0, "upper": 1.0},
    {"kind": "continuous", "name": "x1", "lower": -5.0, "upper": 5.0}
  ]},
  "points": [[0.2, -3.1], [0.5, 1.7]],
  "n_existing": 0
}
```

- どの空間でも schema v2 を書き、`space.parameters` に列の定義を順番に並べる。
  例: `{"kind": "continuous", "name": "Re", "lower": 10000, "upper": 100000000, "scale": "log"}`。
  線形なら `scale` を省略し、読み込み時も省略値を線形とする。空間単体の JSON も
  `schema_version: 2` と `parameters` を使う。
- 0.4.1 までは、全列が線形の連続変数なら設計を v1（`space` は `bounds` と `names`）、
  空間を版なしの `{"bounds", "names"}` で書いていた。どちらも読み込みだけ残し、
  保存し直すと v2 になる。版なしの形式は手書き用にも使える。
- 0.1.0・0.2.0 は v2 の形式を、0.3.0・0.4.0・0.4.1 は未知のキー `scale` を
  拒否するため、旧版が線形と誤読することはなく、v3 は不要。
- `n_existing` は必須キーで、`from_dict` はこれがないファイルを拒否する。

- `from_dict` は、`sample` が受け付けない値を持つ `Design` を作らない。次のどれかに当てはまれば `ValueError`:
  - `schema_version` が未知、未知のキーがある、必須のキーがない
  - `rng` が `"PCG64"` 以外（`"PCG64"` に固定）
  - `versions` に `optiseed`・`numpy`・`scipy` のいずれかがない
  - `space` が `Space` の検証に通らない、`method` が未知、`config` が `method` と対応しない、または Config の値が不正
  - `seed` が範囲外
  - `points` の shape が `(n_samples, n_dim)` でない、有限でない値や bounds の範囲外の値がある
- 再生成に使う `n_samples` は `points.shape[0]` から取る（JSON には別に持たない）。`n_existing > 0` の設計は `augment(points[:n_existing], n_samples - n_existing, space, method, config=config, seed=seed)` で再生成する。
- 保証の範囲:
  - **保存した座標の復元**: JSON から読み込んだ `points` は保存前とビット単位で一致する（Python の `json` は float を往復可能な形で書き出す）。これは常に保証する。
  - **設定からの再生成**: 記録した `method`・`config`・`seed`・`n_samples` で `sample` を再実行すると同じ点になることは、optiseed・numpy・scipy のバージョンと実行環境が同じ場合に限って保証する。numpy の乱数列の互換性方針と、SciPy の最適化結果の環境依存のため、異なる環境での完全一致は保証しない。`versions` はこの判断のために記録する。

### CSV（点群）

- 1行目はヘッダーで `Space.names` をそのまま並べる。区切りはカンマ、インデックス列なし、値は `repr(float)` で書き出す。
- 読み込み時は、ヘッダーが `space.names` と一致すること、全行の列数が一致すること、すべての値が有限の数値であること、bounds の範囲内であることを検証し、違反は `ValueError`（行番号を含める）。

## 3. フェーズとタスク、完了条件

**全フェーズ共通の完了条件:** そのフェーズのタスクがすべて終わり、`scripts/check.sh` が通り、PR の CI（`CI gate`）が成功していること。フェーズ 1 以降は `scripts/check-coverage.sh` のコア層 95% 以上も満たすこと（GUI 層 90% 以上はフェーズ 5 から）。

### フェーズ 0: リポジトリ基盤

**タスク:**
- [ ] 旧実装の `src/`、`examples/`、`uv.lock` を削除する。
- [ ] `README.md`、`pyproject.toml`、`.python-version` を残して書き直す（`.python-version` は `3.12`）。
- [ ] `pyproject.toml` を作る:
  - `requires-python = ">=3.12"`、ビルドは hatchling、src レイアウト
  - 通常の依存は `numpy>=2.0` と `scipy>=1.15` のみ（`qmc.Sobol` と `qmc.LatinHypercube` の `rng=` 引数は SciPy 1.15 から。aerophysics の `scipy>=1.14` をそのまま写さない）。`[project.optional-dependencies] gui = ["streamlit"]`
  - `[dependency-groups]`: `dev`（build、mypy、pytest、pytest-cov、pytest-xdist、ruff、`scipy-stubs>=1.15`）、`docs`（sphinx、numpydoc、テーマ）、`security`（pip-audit）
  - Ruff: `target-version = "py312"`、`line-length = 88`、`select = ["B", "E", "F", "I", "N", "NPY", "RUF", "UP"]`
  - mypy: `strict = true`、`python_version = "3.12"`
  - pytest: `--strict-config --strict-markers`、`--cov=optiseed --cov-branch`、マーカー `package_artifact`（配布物のクリーンインストール検査）と `package_sdist`（そのうち sdist を対象にするもの。aerophysics と同じ）
  - coverage: `[tool.coverage.run] source = ["optiseed"]`、`omit = ["src/optiseed/gui/app.py"]`、`[tool.coverage.report] precision = 2`、`exclude_also`（aerophysics と同じ3項目）
  - console script はこの時点では登録しない（`optiseed` はフェーズ 4、`optiseed-gui` はフェーズ 5 で登録する）
- [ ] インストール可能な最小のパッケージを作る: `src/optiseed/__init__.py`（`__version__` のみ）と `py.typed`。
- [ ] 新しい `uv.lock` を `uv lock` で作る。
- [ ] Sphinx の土台を作る: `docs/conf.py`（numpydoc、doctest 拡張）と `docs/index.rst`。
- [ ] テストを用意する: `tests/test_package.py`（import できること、`__version__` が `pyproject.toml` の version と一致すること）、`package_artifact` マーカー付きの配布物テスト（wheel と sdist をクリーンな仮想環境に extras なしでインストールし、`import optiseed` が成功すること）。
- [ ] scripts を作る（aerophysics から写し、generated-assets・solver-verification 関連を除く）:
  - `scripts/check.sh`: `--check-only`（format を `--check` で実行）、ruff check、ruff format、mypy、check-coverage、docs ビルド（`-W`）と doctest、`uv lock --check`
  - `scripts/check-coverage.sh`: `coverage erase` → `pytest -m "not package_artifact" -n auto` → `coverage report --fail-under=` を層ごとに実行
    - コア層（95% 以上）: `--include="src/optiseed/**/*.py" --omit="src/optiseed/gui/**"`。aerophysics はパッケージ直下にファイルが並ぶ構成なので `src/aerophysics/*.py` で足りるが、optiseed はサブパッケージを持ち、coverage 7 の `*` はディレクトリ区切りをまたがないため `**` を使う。
    - GUI 層（90% 以上）: `--include="src/optiseed/gui/**/*.py"`。計測対象のファイルがない間は判定できないので、この行はフェーズ 5 で追加する。
  - `scripts/check-dependencies.sh`: `security` グループの `pip-audit` で、ロックされた依存を監査する
- [ ] `.github/workflows/ci.yml` を作る:
  - トリガーは `pull_request` と main への `push`。`permissions: contents: read`、ref ごとの `concurrency`
  - uv は `0.9.13` に固定し、`uv sync --all-groups --all-extras --locked` でインストールする
  - `test`: Ubuntu の 3.12 / 3.13 / 3.14、macOS と Windows の 3.13。カバレッジ判定（`scripts/check-coverage.sh`）は Ubuntu 3.14 だけで行い、他は `pytest -m "not package_artifact"`
    - optiseed は aerophysics と違い `.python-version`（`3.12`）を持つため、uv がそれを優先してマトリクスの Python を使わないおそれがある。test ジョブに `env: UV_PYTHON: ${{ matrix.python }}` を設定し、最初のステップで `uv run python --version` を出力して、マトリクスの値と一致しなければ失敗させる。
  - `lint`（`ruff check`）、`format`（`ruff format --check`）、`typecheck`（mypy）
  - `docs`: `sphinx-build -W` と doctest
  - `package-wheel`: `pytest -m "package_artifact and not package_sdist"`、`package-sdist`: `pytest -m "package_artifact and package_sdist"`（aerophysics と同じ振り分けで、各ジョブは自分の配布物だけを検査する）
  - `ci-gate`: 表示名 `name: CI gate`、`if: always()`、`needs` は上の7ジョブ（test、lint、format、typecheck、docs、package-wheel、package-sdist）。aerophysics と同じく、各ジョブの `result` がすべて `success` でなければ `exit 1` する（skipped や cancelled も失敗扱い）
- [ ] `.github/workflows/release.yml` を作る: `v*` タグの push で起動 → タグの指すコミットが main に含まれていること（`git merge-base --is-ancestor`）と、そのコミットで `CI gate` が成功していること（`gh api` で check run を確認）を検証し、満たさなければ失敗（checkout は `fetch-depth: 0`、権限は `contents: write` と `checks: read`） → タグ・`pyproject.toml`・`optiseed.__version__` のバージョン一致を確認 → check-coverage、lint、format check、mypy、docs と doctest → `python -m build` → `package_artifact` テスト → `gh release create`。
- [ ] その他のファイルを作る:
  - `AGENTS.md`: aerophysics と同じ `Git workflow`、`Completion gate`、`Release readiness` の3節。aerophysics の `Completion gate` 内にある `Generated-asset failure procedure` 小節は含めない
  - `DEVELOPMENT.md`、`CHANGELOG.md`（`Unreleased` 欄つき）、`LICENSE`（MIT）、`.gitignore`
  - `.github/pull_request_template.md`: `Summary`、`Why`、`Numerical impact`（aerophysics の `Physical / numerical impact` を optiseed 向けに変更。数値的な影響・seed での再現性・公開 API の変更の欄を含む）、`Verification`、`Tests`
- **持ち込まないもの:** `solver_verification`、`generated-assets`、`needs-verification.sh`、`hatch_build.py`、`scripts/check-generated.sh`、`solver-verification-paths.txt`、`ci.yml` の `generated-assets` ジョブと `solver-verification` ジョブ。

**完了条件:**
- `scripts/check.sh` と `scripts/check.sh --check-only` が通る。
- `scripts/check-coverage.sh` のコア層レポートに `src/optiseed/__init__.py` が含まれていることを出力で確認する（以降のフェーズでも、サブパッケージのファイルが含まれていることを初回に確認する）。
- `scripts/check-dependencies.sh` が通る。
- PR 上で7ジョブと `CI gate` が成功する。わざと1ジョブを失敗させたときに `CI gate` も失敗することを一度確認する。
- test ジョブの各行で、出力された Python のバージョンがマトリクスの値と一致している。

### フェーズ 1: core + metrics

**タスク:**
- [ ] `core/config.py`: `Method` と5手法の Config dataclass（値の検証を含む）。フェーズ 2 の registry が使うので、ここで定義する。
- [ ] `core/design.py`: `Design`（`to_dict` / `from_dict` と復元時の検証を含む）と `QualityReport`。
- [ ] `core/space.py`: `Space` の検証、`names` の自動生成、単位立方体との相互変換、配列のコピーと読み取り専用化、`__eq__`。
- [ ] `core/rng.py`: seed の検証、`None` の実効 seed への解決、`Generator` の生成。
- [ ] `core/validation.py`: 点群・正整数・seed の検証。
- [ ] `metrics/`: 中心化食い違い量、最小点間距離、2次元射影の最小点間距離、MaxPro 基準（対数領域で計算）、被覆半径（`covering.py`、第4節）。

**テスト:**
- `Space`: bounds の shape が `(3,)` や `(2, 3)`、`lower >= upper`、`inf` / `nan` を含む、`names` の個数違い・重複・空文字で `ValueError`。`names` 省略時に `("x0", ...)` になる。
- `Space` の不変性: 元の配列を書き換えても `Space.bounds` が変わらない。`Space.bounds` の要素への代入が失敗する。同じ値の `Space` 同士が等しい。
- 単位立方体の往復: 非単位 bounds（例: `[[-5, 5], [100, 200]]`）で `from_unit_cube(to_unit_cube(x))` が `assert_allclose` で元に戻る。
- seed: `bool`、負の値、`2**63` 以上で `ValueError`。`seed=0` を有効な seed として扱う。`None` の解決結果が範囲内の `int` になる。
- 中心化食い違い量: 既知の点群で `scipy.stats.qmc.discrepancy(method="CD")` と一致する。非単位 bounds の点群でも、正規化した点で計算した値と一致する。
- 最小点間距離: 重複点があれば 0。手計算できる3点で既知値。1点なら `None`。
- 2次元射影: `n_dim = 1` なら `None`。手計算できる例で既知値。
- MaxPro 基準: 手計算できる小さな点群で原論文の式 (5) の値と一致する。いずれかの座標が一致する点対があれば `inf`。点の並べ替えに不変（`assert_allclose` で比較）。
- 被覆半径: 最遠点が頂点になる点群で解析値と一致する。文書化したプローブ点で総当たり計算（`cdist`）した値と一致する。スクランブルなし Sobol 設計でも 0 に潰れない。Sobol の次元上限（21201）を超えても計算できる。

### フェーズ 2: strategies

**タスク:**
- [ ] `strategies/registry.py` と、5手法の生成関数（すべて単位立方体上で点を生成し、`Space.from_unit_cube` で実空間に移す）。
- [ ] Sobol: `scipy.stats.qmc.Sobol(d, scramble=..., rng=Generator)` の `random(n)` で列の先頭 n 点を取る。n が2のべき乗でないと均衡性が失われることを docstring に明記し、SciPy の警告は抑制して docstring の説明に置き換える。
- [ ] LHS: `scipy.stats.qmc.LatinHypercube(d, optimization=..., scramble=..., rng=Generator)` に委譲する。
- [ ] GFP: 一様乱数で候補をちょうど `candidate_ratio * n_samples` 個生成し、貪欲に選ぶ（第4節）。旧実装の「2のべき乗個の Sobol 点を作って切り詰める」方式は使わない。
- [ ] Best Candidate、MaxPro（第4節）。

**テスト（5手法すべてにパラメータ化して適用）:**
- 同じ seed で同じ点が出る（`np.array_equal`）。異なる seed では異なる点が出る（決定的な手法を除く）。
- shape が `(n_samples, n_dim)` で、すべての点が bounds 内。`n_samples = 1` と `n_dim = 1` でも動く。
- LHS: 各次元で、n 個の区間それぞれにちょうど1点ある。`scramble=False` では各点が区間の中心にある。
- GFP: 候補生成関数に要求した個数が `candidate_ratio * n_samples` ちょうどであること（生成関数を差し替えて要求数を記録する）。出力に重複がない。固定した候補集合で、選ばれる順序が期待どおり（同点時は小さい添字を選ぶ）。
- Best Candidate: 固定した候補集合で、最近傍距離が最大の候補が選ばれる。k 点目の候補数が `candidates_per_point * (k - 1)` である。
- MaxPro: 第1段階・第2段階のそれぞれで、初期設計より基準値が悪化しない。`continuous=False` で第2段階を飛ばす。`n_samples = 1` で最適化を行わず初期 LHS の1点を返す。

### フェーズ 3: api + io

**タスク:**
- [ ] `api.py`: `core/` のデータ型の再エクスポートと第2節の公開関数。registry を使った method と config の対応、seed の解決、`versions` の記録。
- [ ] `io/json_io.py` と `io/csv_io.py`（`core/` の型だけを使う）、および `save_design` / `load_design` / `save_points` / `load_points`。
- [ ] `__init__.py` から公開 API を再エクスポートし、`__all__` を定義する。

**テスト:**
- `sample`: 未知の手法名、method と対応しない config、`n_samples` が 0・負・`bool`・float で `ValueError`。`config=None` で既定 Config が使われ `Design.config` に記録される。
- 再現性: `seed=None` で生成した `Design` について、記録された `seed` で `sample` を再実行すると同じ点になる（同一環境）。明示 seed（`0` を含む）でも同様。
- JSON: `save_design` → `load_design` で、`points` がビット単位で一致し、`Design` 同士が等しい。未知の `schema_version`、未知のキー、必須キーの欠落、`rng` が `"PCG64"` 以外、範囲外の seed、method と対応しない config、shape の壊れた `points`、bounds 外の点で `ValueError`。復元した `Design.versions` を書き換えられない。
- CSV: 書き出して読み込むと同じ点になる。ヘッダー不一致、列数の不揃い、非数値、`nan` / `inf`、bounds 外の値で `ValueError`（行番号を含む）。
- `evaluate(design)` が `evaluate_points(design.points, space=design.space)` と一致し、`metrics` を直接呼んだ結果とも一致する。
- `list_methods()` が registry の5手法を返す。

### フェーズ 4: CLI

> 2026-12-15 注記: CLI は 0.2.0 で廃止した（非推奨期間なし）。利用者は GUI を、スクリプトと AI エージェントは Python API（`optiseed.api`）を使う。以下は当時の計画の記録として残す。

**タスク:**
- [ ] `cli.py`: `sample`（`--method`、`--n`、`--bounds` または `--space` JSON、`--seed`、`--config` JSON、`--out` で `.json` なら Design、`.csv` なら点群）、`evaluate`（Design JSON、または CSV と `--space`）、`methods` の3コマンド。出力は短い要約だけ。
- [ ] `pyproject.toml` に `optiseed = "optiseed.cli:main"` を登録する。

**テスト:**
- 5手法すべてで、非単位 bounds、既定 Config と明示 Config、`seed=0` を含む固定 seed について、CLI が書き出した JSON の点が `api.sample` の結果と `np.array_equal` で一致する。
- `evaluate` の出力値が `api.evaluate` と一致する。`methods` が `list_methods()` と同じ一覧を出す。
- 各コマンドの正常系で終了コード 0。存在しないファイル、未知の手法、不正な bounds、不正な config JSON で、原因を示すエラーメッセージを stderr に出して終了コード 2（argparse の誤用）または 1（入力値の誤り）を返す。

### フェーズ 5: GUI

**タスク:**
- [ ] `gui/state.py`: ウィジェットの値を `api.sample` の引数に変換する純粋関数。
  - seed は `st.text_input` で10進整数の文字列として受け取り、空欄は `None` に変換する。`st.number_input` は JavaScript との受け渡しで `2**53 - 1` を超える整数を正確に扱えず、API の上限 `2**63 - 1` までの実効 seed を再入力できないため使わない。
- [ ] `gui/app.py`: Streamlit 画面。表示は `st.dataframe` に numpy 配列か dict を渡し、pandas は直接使わない。
- [ ] `gui/__init__.py` の `main()`: `streamlit` を関数内で import し、入っていなければ `RuntimeError`（`pip install "optiseed[gui]"` を案内）。`pyproject.toml` に `optiseed-gui = "optiseed.gui:main"` を登録する。
- [ ] `scripts/check-coverage.sh` に GUI 層の判定（90% 以上）を追加する。

**テスト:**
- `streamlit.testing.v1.AppTest` で画面を動かし、ウィジェットに値を入力して生成した点が、同じ入力での `api.sample` と `np.array_equal` で一致する（5手法、非単位 bounds、seed は `0`・`2**53 + 1`・`2**63 - 1` を含む）。
- `gui/state.py` の変換関数の単体テスト（既定値、不正な入力で `ValueError`）。
- `streamlit` がないときの `main()` が `RuntimeError` を出す（`sys.modules` を差し替えて検証）。
- GUI なしの動作: `package-wheel` / `package-sdist` ジョブで、extras なしのクリーンな環境に配布物をインストールし、`optiseed methods` が成功し、`import optiseed` で `streamlit` が import されないことを確認する（`--all-extras` で作った開発環境とは別に確認するため）。

**完了条件（共通に加えて）:** GUI 層のカバレッジ 90% 以上。

### フェーズ 6: docs

**タスク:**
- [ ] Sphinx + numpydoc で、使い方、API リファレンス、各手法の説明（第4節）、CLI と GUI の使い方を書く。
- [ ] 公開関数とクラスの docstring に、実行できる例（doctest）を入れる。
- [ ] `README.md` を最終的な API に合わせて更新し、`CHANGELOG.md` の `Unreleased` に記録する。

**完了条件（共通に加えて）:** `sphinx-build -W` と doctest が通る。README の例が実行できる。

### テストの共通方針

- 生成経路の比較（同じ seed、API と GUI）は `np.array_equal` で完全一致を求める。
- 数学的な性質（並べ替えへの不変性、スケーリングの往復）は、浮動小数点の計算順序で値が揺れるため `np.testing.assert_allclose` に明示的な許容誤差を付けて比較する。

## 4. 各手法のアルゴリズム概要と参考文献

すべての手法は単位立方体 `[0, 1]^d` 上で点を作り、最後に `Space.from_unit_cube` で実空間へ移す。距離はユークリッド距離。

- **Sobol**
  - 2進の生成行列で作る低食い違い量列。`scramble=True` では、SciPy の実装どおり線形行列スクランブル（LMS）とデジタルシフトを乱数で行う。列の先頭 n 点を使い、n が2のべき乗のときに均衡性が最もよい。
  - 参考文献: Sobol', I. M. (1967). On the distribution of points in a cube and the approximate evaluation of integrals. *USSR Computational Mathematics and Mathematical Physics*, 7(4), 86–112.
- **LHS（random-cd 最適化つき）**
  - 各次元を n 個の等確率区間に分け、各区間に1点ずつ置く。`random-cd` は、同じ列の中で2要素を入れ替えて中心化食い違い量が下がれば採用する操作を、改善が一定回数続かなくなるまで繰り返す（SciPy の実装。反復の上限は SciPy 内部で決まり、公開引数はない）。
  - 参考文献: McKay, M. D., Beckman, R. J., & Conover, W. J. (1979). Comparison of three methods for selecting values of input variables in the analysis of output from a computer code. *Technometrics*, 21(2), 239–245. / Damblin, G., Couplet, M., & Iooss, B. (2013). Numerical studies of space-filling designs: optimization of Latin Hypercube Samples and subprojection properties. *Journal of Simulation*, 7(4), 276–289.
- **Greedy Farthest Point（GFP）**
  - 一様乱数で候補を `candidate_ratio * n` 個作る。1点目は候補の中から乱数で1つ選ぶ。以降は、選択済みの点への最近傍距離が最大の候補を1点ずつ選ぶ（同点なら添字の小さい候補）。最近傍距離は候補ごとに保持し、1点選ぶたびに更新する（計算量 O(候補数 × n × d)）。
  - 参考文献: Gonzalez, T. F. (1985). Clustering to minimize the maximum intercluster distance. *Theoretical Computer Science*, 38, 293–306.
- **Best Candidate**
  - 1点目は一様乱数で選ぶ。k 点目（k ≥ 2）は、一様乱数で `candidates_per_point * (k - 1)` 個の候補を作り、既存の点への最近傍距離が最大の候補を採用する（同点なら添字の小さい候補）。GFP と違い、候補を毎回作り直す。
  - 参考文献: Mitchell, D. P. (1991). Spectrally optimal sampling for distribution ray tracing. *ACM SIGGRAPH Computer Graphics*, 25(4), 157–164.
- **MaxPro**
  - 基準（原論文の式 (5)）:
    $$\psi(D) = \left[ \frac{1}{\binom{n}{2}} \sum_{i<j} \frac{1}{\prod_{k=1}^{p} (x_{ik} - x_{jk})^2} \right]^{1/p}$$
    これを最小化すると、すべての部分空間への射影で点が離れる。ある点対で1つでも座標が一致すると ψ は無限大になる。数値的には対数領域（log-sum-exp）で計算する。
  - `n_samples = 1` では ψ が定義できず（分母の組み合わせ数が 0）、入れ替える2行もないので、初期 LHS の1点をそのまま返し、両段階とも行わない。
  - 最適化は原論文第3節に従う2段階で行う。第1段階: LHS から始め、同じ列の2要素を入れ替える焼きなましで、ψ を最小にする Latin hypercube を探す（`swap_iterations` 回）。焼きなましは悪化する交換も確率的に受け入れるので、初期設計を含む探索中の最良解を保持し、それを第1段階の結果として第2段階に渡す。第2段階（`continuous=True` のとき）: 第1段階の結果を初期値にして、log ψ を `scipy.optimize.minimize(method="L-BFGS-B", bounds=[(0, 1)] * (n * p))` で連続最適化する（`max_iterations` 回まで）。第2段階で ψ が改善しなければ第1段階の結果を返す。
  - 参考文献: Joseph, V. R., Gul, E., & Ba, S. (2015). Maximum projection designs for computer experiments. *Biometrika*, 102(2), 371–380.
- **既存点群への追加（augment）**
  - 既存点を `Space.to_unit_cube` で正規化し、新しい点だけを単位立方体で作る。共通の貪欲選択は `strategies/_greedy.py`（固定点から初期化する farthest-first、MaxPro 基準の逐次選択）に置き、候補選択機能でも再利用する。
  - GFP: 一様候補 `candidate_ratio * n_new` 個から、最近傍距離を既存点で初期化した farthest-first で選ぶ（ランダムな1点目は使わない）。
  - Best Candidate: 新しい k 点目は `candidates_per_point * (n_existing + k - 1)` 個の新しい候補のうち、既存点と追加済みの点への最近傍距離が最大のもの。
  - MaxPro: 目的関数は全体の ψ から「既存点どうしの対」を除いたもの（新しい点に依存しない定数なので、除いても最適解は同じ。既存点が座標を共有しても無限大にならない）。一様候補 `100 * n_new` 個から R の `MaxProAugment` と同じ逐次貪欲選択で初期点を作り、新しい点どうしの座標交換による焼きなまし（`swap_iterations`）、新しい点だけの L-BFGS-B（`continuous`、`max_iterations`）を行う。LHS から始める案、貪欲のみ、貪欲＋L-BFGS-B と比較したベンチマーク（`scripts/augment_benchmark.py`）で、新しい点を含む対の ψ の平均が全ケースで最良だった（10 次元では貪欲＋L-BFGS-B との差はシード間の標準偏差より小さい）。新しい点を含む対のみを保持し、メモリは `O(n_new * (n_existing + n_new))`。
  - 共通: 既存点または追加済みの点と一致する候補（MaxPro では座標を共有する候補）は選ばない。一致の判定は単位立方体と、返す座標（`Space.from_unit_cube` で戻した値と入力の既存点）の両方で行う（写像の丸めで、単位立方体では異なる候補が既存点と同じ値に戻ることがあるため）。MaxPro の第2段階の結果が返す座標で座標を共有する場合は、その結果を使わない。第2段階では目的関数や勾配が有限でない試行点（非正規化数の座標の近くでのオーバーフローなど）を実行不可能として扱う。有効な候補が足りないとき（シードの再利用で候補が既存点と一致する場合など）は同じ Generator から候補を追加で引き、最大 10 回で足りなければ `ValueError`。既存点は単位立方体に変換したあと C 連続の float64 に揃え、メモリ配置（F 順、ストライド、JSON 復元）で結果が変わらないようにする。
  - Sobol と LHS は既存点群の周りに点を足すと構造（デジタルネット、各層1点）を保てないので拒否する。optiseed の Sobol 設計は、同じ seed で `sample(n + m)` を呼べば先頭 n 点が変わらない（テストで確認）。
  - 参考文献: Joseph, Gul & Ba (2015)（上記）。
- **制約付き候補生成（feasible_candidates）**
  - 検証済みの構文木から、数値列と定数（`pi`、`e` を含む）の加減、単項符号、定数倍、非零定数による除算で表せる不等式を実座標の `A x ≤ b` に変換する。連鎖比較は隣接する対に分け、同じ行の `and` は全項が線形のときだけ使う。`or`、`not`、名義列、関数、累乗、列どうしの積などを含む行は丸ごと抽出対象から外す。厳密不等号は範囲推定時だけ等号を許す。
  - 整数・離散数値列を上下限の区間に緩和し、制約の線形性を保つため、対数尺度の列も含めて線形に単位区間へ写す。HiGHS（`scipy.optimize.linprog`）で連続列ごとに最小値と最大値を求める。式の丸め誤差を見込み、双対解から求めた境界を外側へ `1e-8`（許容誤差の10倍）広げて [0, 1] に収める。係数や中間結果が非正規化数になるなど、相対誤差の見積もりが使えない行は範囲推定から除く。求解に失敗した場合は、それまでに得た境界もすべて破棄する。対数尺度の列は、縮小した区間の両端を元の単位に戻してから対数尺度で正規化する。変換の丸め誤差を見込んで外側へ広げ、[0, 1] に収める。Sobol' 列の連続列だけをこの区間へアフィン変換してから実座標・水準に戻す。線形計画はすべて `strategies/_linprog.py` の 1 本のスレッドで解く。HiGHS は呼び出し元のスレッドごとに作業用スレッドを作り、呼び出し元の終了時に片付けるが、Windows ではこの片付けでプロセスが落ちることがある（SciPy 1.18.1 で確認）。GUI は操作のたびに新しいスレッドで動くため、直接は呼ばない。
  - 実行可能集合 F を含む箱 B で一様に候補を作ると、F 内の任意の部分集合 S に入る条件付き確率は `(μ(S)/μ(B))/(μ(F)/μ(B)) = μ(S)/μ(F)`。したがって箱を縮めても F 上の相対的な重みは変わらない。体積は各列の正規化座標（対数尺度の列では対数座標）で測る。混合空間では連続列の体積と有限列の水準の数え上げの積を使い、水準の抽出規則は変えない。有限長の Sobol' 列には近似誤差があり、独立標本とはみなさない。
  - 定数だけの部分式は述語と同じ浮動小数点演算で評価する。棄却法の LP には従来どおり元の係数と丸め誤差を見込んだ右辺を渡し、棄却法で十分な点が集まれば同じシードの候補プールを維持する。hit-and-run では不等式行ごとに相殺前の係数の絶対値の和を列ごとに保持し、丸め誤差上限（最大深さ × 4 × 機械イプシロン × この和）以内の不確かな係数を 0 に置き換える。信頼できる係数が 1 つも残らない行は歩行から外し、明らかな矛盾が確認できたときだけ `ValueError` とする。
  - hit-and-run では不等式と箱の境界を単位立方体へ変換し、行ごとにスケールしたうえで法線を単位化する。符号付き内接半径を最大にする LP で内点を求める。失敗時は前処理なしで再試行し、なお失敗したときは立方体の中心 `[0.5, ..., 0.5]` が内点なら使う。ステータスだけで解なしと判定しない。単位立方体内の点は `||u|| ≤ √d` を満たすため、非負の双対重み w で `wᵀb + √d ||wᵀA||` が許容誤差を超えて負になることを確認する。正の半径の内点が得られない退化領域や数値失敗では `ValueError` とする。
  - 内点から対数障壁の減衰 Newton 法で解析中心を近似する（最大1000回。ニュートン減少量が 1e-3 未満で終了し、0.25 を超えたままなら `ValueError`）。各行を境界までの余裕で割った行列の特異値分解を使い、障壁のヘッセ行列が単位行列になるよう座標変換する。細い斜めの領域でも長軸に沿って大きく動ける。変換後の各行の余裕に対する法線のノルムは1以下なので、単位球は領域に含まれる。
  - 次元 d の変換後の座標で最大64本の鎖を独立な方向と半径（0〜0.9 の一様乱数）から始める。標準正規ベクトルの方向に全不等式が許す弦を求め、その上で一様に移動する。最初の `10 d²` 遷移を捨て、その後 `4 d` 遷移ごとに単位立方体へ戻して `[0, 1]` に収め、元の単位へ変換した点を候補とする。内部遷移は評価予算に数えない。候補は非線形条件を含む元の述語で全件検査する。方向を固定した弦上の条件付き一様分布からの更新は多面体の一様分布を保つ。アフィン変換の体積倍率は一定で、定常時に非線形条件で絞っても実行可能部分で一様となる。有限回の混合と独立性は保証しない。参考文献は Smith (1984), Efficient Monte Carlo Procedures for Generating Points Uniformly Distributed Over Bounded Regions と [Lovász (1999), Hit-and-run mixes fast](https://doi.org/10.1007/s101079900093)。
- **候補集合からの選択（select）**
  - 利用者が与えた有限の候補集合（制約を満たす点、格子、実験可能な点のプール）から `n_samples` 点を選ぶ。候補と既存点を `Space.to_unit_cube` で正規化する。返す座標で一致する候補（`-0.0` と `0.0` は同じ）と既存点に一致する候補を先に除き（重複は先頭の添字だけを残す）、残りから `strategies/_greedy.py` の共通処理で貪欲に選ぶ。乱数は使わない。
  - 既存点がないとき、1点目は単位立方体の中心に最も近い候補。同点は添字の小さい候補。格子上の 1/3 と 2/3 のように数学的に等しいスコアが丸めで異なることがあるので、相対差 `1e-9` 未満を同点とみなす（`TIE_TOLERANCE`。select だけで使い、sample と augment の結果は変わらない）。
  - maximin: 既存点で最近傍距離を初期化した farthest-first（`farthest_first_continue` に許容差を渡す）。
  - maxpro: 既存点と選択済みの点について、候補が MaxPro の和に加える項が最小の候補を選ぶ（R の `MaxProAugment` と同じ逐次規則）。格子では全候補が既存点と座標を共有して基準が無限大になるため、Joseph, Gul & Ba (2020) の式 (9) の離散数値因子の項 `(|x_ik − x_jk| + 1/m_k)^2` を使う。候補と既存点の相異なる行の中で値が重複する次元を離散（`m_k` はその次元の相異なる値の数）、重複しない次元を連続（元の項 `(x_ik − x_jk)^2`）とする。式は NSF の著者稿（par.nsf.gov/servlets/purl/10199193）で確認した。
  - 計算量: どちらも候補ごとのスコアを1点選ぶたびに更新し、時間 `O(N (E + n) d)`、メモリ `O(N d)`（N 候補数、E 既存点数、n 選ぶ点数）。100,000 × 10 の候補でもペア行列は作らない（テストで tracemalloc により確認）。
  - 参考文献: Gonzalez (1985)、Joseph, Gul & Ba (2015)（上記）。/ Joseph, V. R., Gul, E., & Ba, S. (2020). Designing computer experiments with multiple types of factors: the MaxPro approach. *Journal of Quality Technology*, 52(4), 343–354.
- **中心化食い違い量（評価指標）**
  - 点群が一様分布からどれだけずれているかを、すべての部分空間を考慮して測る指標。SciPy の `method="CD"` は平方根を取らない定義で、値は次元に依存するため、次元の異なる点群どうしの比較には使わない。
  - 参考文献: Hickernell, F. J. (1998). A generalized discrepancy and quadrature error bound. *Mathematics of Computation*, 67(221), 299–322. / Fang, K. T., Lin, D. K. J., Winker, P., & Zhang, Y. (2000). Uniform design: Theory and application. *Technometrics*, 42(3), 237–248.
- **被覆半径（fill distance、評価指標 `covering_radius`）**
  - 単位立方体内の点から最も近い設計点までの距離の最大値 $h(D) = \max_{x \in [0,1]^d} \min_i \lVert x - p_i \rVert_2$。小さいほどよい。最大の空白領域を測るので、最適化の初期点として探索漏れがないかを見る。
  - 推定方法: スクランブル付き Sobol' 列の先頭 $2^{14}$ 点と、$d \le 10$ のときは立方体の $2^d$ 個の頂点をプローブ点とし、最近傍設計点までの距離の最大値を取る。10 次元未満では `scipy.spatial.KDTree` を使い、10 次元以上では設計点も最大 1024 行ずつに分け、行列積から二乗距離を求める。桁落ちを避けるため、各バッチの最大値と丸め誤差の範囲で競合するプローブは座標差から再計算する。スクランブルの Generator は固定の 128 ビット定数（$2^{64}$ 以上）を entropy とする `SeedSequence` から作る。optiseed の seed は $[0, 2^{63})$ の整数なので、どの seed でもこの Generator は再現できない。これにより、プローブ点が optiseed の生成する設計（スクランブルなし Sobol など）と系統的に一致して推定値が 0 に潰れることを避ける（有限個の座標が偶然一致することはあり得るが、推定値への影響は小さい）。Sobol の次元上限（21201）を超える場合は同じ Generator の一様乱数をプローブ点にする。メモリを抑えるため、プローブ点は最大 1024 行ずつ生成・照会する。プローブ点は次元だけで決まり、numpy / scipy のバージョンを固定すれば決定的（サンプラーと同じ保証）。プローブ点は立方体内にあるので（丸め誤差を除き）真の値の下界であり、高次元では過小評価が大きくなり得る。
  - 混合空間では有限な組合せが 16,384 通り以下なら全列挙し、それ以外では同じ乱数列を実値・コードに変換する。頂点は追加しない。
  - `constraint` 指定時は実行可能なプローブだけを採用する。全列挙の場合は被覆半径と実行可能割合を厳密に求める。それ以外では先頭の実行可能な 16,384 点を集めるまで同じ列を延長し、最大 $2^{20}$ 点（`MAX_TESTED_PROBES`）で打ち切る。不足時は得られた点だけで推定するため、下界が粗くなり得る。実行可能割合は最終バッチ全体を含む合格数を検査数で割る。連続空間の追加頂点は実行可能なものだけを被覆半径に用い、割合には含めない。頂点を含めて実行可能な点がなければ `reference_points` を案内する `ValueError` とする。
  - `reference_points` 指定時は空間内の空でない参照点群について、各参照点から最近傍の評価点までの距離の最大値を厳密に求める。
  - 参考文献: Johnson, M. E., Moore, L. M., & Ylvisaker, D. (1990). Minimax and maximin distance designs. *Journal of Statistical Planning and Inference*, 26(2), 131–148. / Pronzato, L., & Müller, W. G. (2012). Design of computer experiments: space filling and beyond. *Statistics and Computing*, 22(3), 681–701.

## 5. GitHub 設定のレビュー

対象は optiseed リポジトリ（個人アカウント所有）に適用済みの設定。設定画面と CI の実行結果は確認しておらず、依頼に書かれた設定内容を前提に評価した。

### 結論

現状のまま運用してよい。変更は必須ではない。運用上の注意として、admin 権限による迂回は緊急時に限ること、main の最新への追従は手動で行うことを AGENTS.md の `Git workflow` に書く。

### 項目ごとの評価

1. **squash のみ・linear history 必須:** 整合している。squash マージは main に1コミットだけを足すので linear history の要件を常に満たす。main の各コミットが PR 単位になり、`git bisect` や `CHANGELOG.md` との対応が取りやすい。
2. **ブランチの自動削除:** 妥当。squash 後の PR ブランチは main の履歴に残らないので、残しておく意味がない。
3. **削除と force push の禁止:** 妥当。main の履歴を書き換えられないことは、seed での再現性を履歴から追うためにも必要。
4. **PR 必須（承認 0）とレビュースレッドの解決必須:** 単独開発では妥当。承認者がいなくても PR と CI を必ず通り、エージェントや自分が残した指摘を解決するまでマージできない。共同開発者が増えたら承認数 1 以上を検討する。
5. **必須チェックは `CI gate` のみ:** 妥当。ci.yml のジョブ ID は `ci-gate`、表示名は `name: CI gate` で、必須チェックは表示名で照合されるので一致する。`if: always()` と全 `needs` の `result` 判定により、1ジョブでも失敗・スキップすれば `CI gate` も失敗する（フェーズ 0 の完了条件で実際に確認する）。CI のジョブを増減しても Ruleset を変えずに済む。
6. **main の最新に追いついていることの必須化と auto-merge:** 妥当だが手間がある。auto-merge は PR ブランチを自動では更新しないので、main が進むと PR は「Update branch」（または `gh pr update-branch`）待ちで止まり、更新後に CI が再実行される。競合があれば手動で解決する必要がある。GitHub の merge queue は Organization 所有のリポジトリでしか使えないため、ここでは選択肢にならない。並行 PR が少ないうちはこのままでよい。追従の手間が目立ってきたら追従の必須を外す選択肢もあるが、その場合はマージ前の統合状態での検証が弱まり、main への push で走る CI の失敗を即座に直す運用で補う必要がある。
7. **admin / maintain ロールの迂回:** 個人アカウント所有のリポジトリでは、権限は owner と collaborator の2区分で、maintain ロールは存在しない（Organization の権限区分）。実際に迂回できるのは owner のみと考えてよい。迂回は CI 自体の障害など緊急時に限る運用とする。迂回を設定で禁止しても owner は Ruleset 自体を変更できるため、完全な防止にはならない。
8. **タグ起動のリリース:** 問題ない。Ruleset の対象は main ブランチで、`v*` タグの push は対象外なので、`release.yml` の起動を妨げない。ただし、タグは main 以外のコミットにも付けられ、`release.yml` のチェックは通常の CI の全 OS・Python マトリクスを含まない。そこで、リリースの対象は main 上で `CI gate` が成功したコミットに限り、それを `release.yml` の最初のステップで検証する（フェーズ 0 のタスク）。GitHub 設定の変更は不要。

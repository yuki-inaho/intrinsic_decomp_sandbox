# intrinsic_decomp_sandbox: 変分法の内在画像分解・Retinex 分解（Fu 2019 / STAR 2020 / JieP 2017）の Go＋Python 実装

RGB 画像 `I` を反射率 `R`（RGB）とシェーディング／照明 `S`（1 チャンネル）に `I ≈ R × S` で分ける、学習を使わない変分法の手法を 3 つ、
Go で書いたソルバを Python から呼ぶパッケージ `intrinsic_decomp` として実装したものです。3 手法は同じ API で呼べ、手法の追加は Go と Python に 1 つずつのファイルと登録 1 行で済む構成にしています（[docs/architecture.md](docs/architecture.md)）。

| 手法名 | 論文 | 向いている用途 | Go バックエンド |
| :--- | :--- | :--- | :--- |
| `fu2019` | G. Fu, Q. Zhang, C. Xiao, *Towards High-Quality Intrinsic Images in the Wild*, ICME 2019 | 内在画像分解（反射率の正確さ） | CPU 最適化した 6 系統（AVX2/AVX-512 アセンブリを含む） |
| `star2020` | J. Xu et al., *STAR: A Structure and Texture Aware Retinex Model*, IEEE TIP 2020 | 低照度補正（模様と輪郭を残す） | `go`（並列 PCG） |
| `jiep2017` | B. Cai et al., *A Joint Intrinsic-Extrinsic Prior Model for Retinex*, ICCV 2017 | 低照度補正（照明むらの平準化と模様の保持） | `go`（並列 PCG） |

どの手法にも式どおりの NumPy 参照実装（バックエンド `numpy`）があり、Go 版との一致をテストしています（STAR・JieP は平均差 1e-16 程度）。
STAR と JieP は論文の式から実装し、公式の MATLAB コードは複製していません（式の読み方と、論文に値がない点の決め方は [docs/algorithm.md](docs/algorithm.md)）。

**できているもの:** Go コアと ctypes ラッパー、3 手法の NumPy 参照、評価指標（si-MSE、LMSE、WHDR）、正解付き合成画像・白飛び・低照度の生成、
CC0／パブリックドメインの自然画像、CGIntrinsics（CC BY 4.0）4 枚の例題、手法共通の低照度強調、テスト（Go と pytest）、ベンチマーク、
実行済みノートブック [notebooks/intrinsic_decomp_demo.ipynb](notebooks/intrinsic_decomp_demo.ipynb) とその PDF [docs/intrinsic_decomp_demo.pdf](docs/intrinsic_decomp_demo.pdf)。
**まだのもの:** Fu 論文の評価データ（IIW/SAW）での WHDR・AP の再現（配布サイトにこの作業環境から接続できなかったため、[docs/datasets.md](docs/datasets.md)）。
作業の計画と記録は [temp/](temp/) の 2 つの作業書（第 1 期 `workdoc_Dec21-2026_intrinsic_fu_go_python.md`、第 2 期 `workdoc_Dec21-2026_multi_method_refactor.md`）。

## 使い方

必要なもの: Linux x86-64、Go ≥ 1.26（cgo）、uv。PDF 化には xelatex と Noto CJK フォント。

```bash
uv sync                      # 依存を入れ、ビルドフックが Go 共有ライブラリ（libintrinsicdecomp.so）を作る
just --list                  # タスク一覧
```

```python
import intrinsic_decomp as idc
from intrinsic_decomp import enhance, images, synthetic

img = images.load("coffee")                      # H×W×3, float in [0, 1]（uint8 も可）
res = idc.decompose(img)                         # 既定は fu2019、backend="auto"（使える最速の Go バックエンド）
res.reflectance, res.shading, res.iterations, res.converged, res.backend, res.history

dark = synthetic.darken(img)                     # 0.25 倍してガンマ 1.5 の低照度版
res = idc.decompose(dark, "jiep2017")            # "star2020" も同じ
bright = enhance.relight(res, gamma=2.2)         # E = R ⊙ S^(1/2.2)、どの手法の結果にも使える
idc.decompose(dark, "star2020", params=idc.Star2020Params(alpha=0.002), backend="go", workers=4)
idc.method_names(), idc.available_backends("fu2019")
```

存在しない手法・バックエンド、CPU が対応しないバックエンド、別の手法のパラメータ型を渡すと例外になります（`UnknownMethodError`、`BackendUnavailableError`、`TypeError`）。黙って別のものに切り替えることはしません。

## 低照度強調の比較

照明が 8 倍変わる中に幅 2 画素・明暗比 2 の縞がある合成画像で、分解してから `relight` したときの「照明比」（右 1/4 と左 1/4 の平均の比）と
「暗部の縞コントラスト」を測りました（条件は作業書 §2.2 で事前に固定、[docs/lowlight_eval.json](docs/lowlight_eval.json)）。

| | 照明比（入力 4.79、理想 2.04） | 暗部の縞コントラスト（入力 2.03、理想 2.01） |
| :--- | ---: | ---: |
| 大域ガンマ（分解なし、対照） | 2.04 | 1.38 |
| `fu2019` | 3.80 | 1.41 |
| `star2020` | 3.35 | 1.93 |
| `jiep2017` | **2.05** | **1.85** |

JieP は照明むらを理想どおりに縮めつつ縞をほぼ残し、目標（照明比 ≤ 3.0、縞 ≥ 1.6）を満たしました。
STAR は縞を最もよく残しましたが、照明の傾きを縮め切れず照明比の目標には届きませんでした（論文どおり重みを 2 乗すると、暗い画像で照明がほぼ平らになるため。[docs/algorithm.md](docs/algorithm.md)）。
暗くした自然画像での見え方はノートブック §14 にあります。

## 実行時間

640×480、Intel Xeon（AVX-512 対応）4 vCPU の共有 VM。実行ごとに ±20% 程度ぶれます。

**fu2019 のバックエンド**（30 反復固定、5 回の中央値、4 ワーカー、[docs/benchmark.md](docs/benchmark.md)）:

| backend | 加える最適化 | 時間 [s] | NumPy 比 |
| :--- | :--- | ---: | ---: |
| `numpy` | 参照実装（float64、pocketfft の rfft2） | 1.977 | 1.00× |
| `go-naive` | Go float64、complex128 の行・列 FFT、1 スレッド | 9.198 | 0.21× |
| `go-parallel` | ＋ goroutine 並列化 | 2.547 | 0.78× |
| `go-soa64` | ＋ SoA 配置、バッチ Stockham FFT、実画像 2 枚を 1 回の複素 FFT に詰める、キャッシュブロッキング | 0.945 | 2.09× |
| `go-soa32` | ＋ float32 | 0.814 | 2.43× |
| `go-avx2` | ＋ AVX2/FMA アセンブリ（radix-2/4 専用と汎用 radix-r） | 0.331 | 5.97× |
| `go-avx512` | ＋ AVX-512F アセンブリ | 0.366 | 5.40× |

**手法別**（暗くした coffee、既定パラメータで各自の停止則まで、3 回の中央値、[docs/benchmark_methods.md](docs/benchmark_methods.md)）:

| 手法 | 反復 | NumPy [s] | Go 1 ワーカー [s] | Go 4 ワーカー [s] | NumPy 比 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `fu2019`（go-avx512） | 59 | 4.12 | 1.54 | 0.68 | 6.0× |
| `star2020`（go） | 7 | 20.95 | 9.80 | 4.43 | 4.7× |
| `jiep2017`（go） | 6 | 7.76 | 3.58 | 1.58 | 4.9× |

STAR・JieP の重い部分は空間的に変わる重みの線形方程式で、FFT で対角化できないため Fu 用の FFT/AVX 部品は使えません。
Go 版は融合ステンシルの PCG を行単位で並列化しています（ワーカー数を変えても結果はビット単位で同じ）。

## 精度（正解付き合成データと CGIntrinsics）

固定した 12 シーン（256×256）の反射率 si-MSE の中央値は、fu2019 0.0043、STAR 0.0040、JieP 0.0084、ベースライン（一定シェーディング 0.0106、輝度シェーディング 0.0086）。
CGIntrinsics（CC BY 4.0）の 4 枚では手法ごとの得意不得意が分かれました（ノートブック §10・§13、[data/cgintrinsics](data/cgintrinsics)）。
白飛び（露出 ×1.5〜×3 でクリップ）では Fu の誤差が単調に悪化します（§4）。

## 構成

```
go/fft, go/simd, go/vfft   Fu 用の FFT 部品（スカラー FFT、AVX2/AVX-512 バタフライ、SoA バッチ FFT と 2D ソルバ）
go/imgops                  STAR・JieP 共通: Neumann 差分、3×3 フィルタ、重み付きラプラシアン、並列 PCG
go/method                  手法インターフェース、レジストリ、共通の検証
go/methods/fu2019          Fu の ADMM ソルバ（6 バックエンド）
go/methods/star2020, jiep2017, internal/retinex
go/capi                    C ABI（-buildmode=c-shared）。registry.go が手法を登録
src/intrinsic_decomp       Python: api, core, registry, _native, ops, methods/, enhance, metrics, synthetic, baselines, images, datasets
tests/  benchmarks/  scripts/  notebooks/  docs/
```

## よく使うコマンド

```bash
just test            # go test ./... と pytest
just lint            # ruff check / ruff format --check / go vet / gofmt
just bench           # docs/benchmark.* と docs/benchmark_methods.*
just eval            # docs/synthetic_eval.json（fu2019 の合成評価・白飛び・アブレーション）
just eval-lowlight   # docs/lowlight_eval.json（3 手法の低照度評価）
just notebook        # ノートブックを作り直して実行
just pdf             # docs/intrinsic_decomp_demo.pdf
just fetch-dataset '<regex>' 8   # CGIntrinsics から追加で数枚取得（tmp/ に保存）
```

## 画像・データ・コードのライセンス

例に使う写真は scikit-image 同梱の CC0／パブリックドメインのもので、リポジトリには複製していません。CGIntrinsics の 4 枚は CC BY 4.0 で、帰属表示付きで同梱しています（[data/SOURCES.md](data/SOURCES.md)）。
STAR・JieP は論文の式から独自に実装したもので、各論文の公式コードは含みません。

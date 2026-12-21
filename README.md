# intrinsic_image_fu_sandbox: 内在画像分解（Fu, Zhang, Xiao ICME 2019）の Go＋Python 実装

G. Fu, Q. Zhang, C. Xiao, *Towards High-Quality Intrinsic Images in the Wild*, ICME 2019 の手法を、
Go で書いたソルバ（CPU 最適化した 6 バックエンド）を Python から呼ぶパッケージ `intrinsic_decomp` として実装したものです。
RGB 画像 `I` を反射率 `R`（RGB）とシェーディング `S`（白色光の 1 チャンネル）に `I ≈ R × S`, `I ≤ S` で分けます。
論文の手法は学習を使わない最適化（L0 反射率スパース項＋シェーディング平滑項＋絶対スケール項を ADMM と FFT で解く）なので、全体を CPU で再現しています。

![640×480・30 反復の実行時間](docs/benchmark.png)

**できているもの:** Go コア（自作 FFT、AVX2/AVX-512 アセンブリのカーネル、6 バックエンド）と ctypes ラッパー、式どおりの NumPy 参照実装、
評価指標（si-MSE、LMSE、WHDR）、正解付き合成画像と白飛びの生成、CC0/パブリックドメインの自然画像、低照度強調、テスト（Go と pytest）、
ベンチマーク、実行済みノートブック [notebooks/intrinsic_fu_demo.ipynb](notebooks/intrinsic_fu_demo.ipynb) とその PDF [docs/intrinsic_fu_demo.pdf](docs/intrinsic_fu_demo.pdf)。
CGIntrinsics（CC BY 4.0）から 4 枚を取得し、正解反射率と比べる例題も入れています（[data/cgintrinsics](data/cgintrinsics)、ノートブック §10）。
**まだのもの:** 論文の評価データ（IIW/SAW）での WHDR・AP の再現。配布サイトにこの作業環境から接続できなかったため（[docs/datasets.md](docs/datasets.md)）。
作業の計画と記録は [temp/workdoc_Dec21-2026_intrinsic_decomp_go_python.md](temp/workdoc_Dec21-2026_intrinsic_decomp_go_python.md)。

## 使い方

必要なもの: Linux x86-64、Go ≥ 1.26（cgo）、uv。PDF 化には xelatex と Noto CJK フォント。

```bash
uv sync                      # 依存を入れ、ビルドフックが Go 共有ライブラリを作る
just --list                  # タスク一覧
```

```python
import intrinsic_decomp as ifu
from intrinsic_decomp import images

img = images.load("coffee")  # H×W×3, float in [0, 1]（uint8 も可）
res = ifu.decompose(img)  # backend="auto": go-avx512 → go-avx2 → go-soa32 の順に選ぶ
res.reflectance, res.shading, res.iterations, res.converged, res.backend
ifu.decompose(img, ifu.Params(lambda_s=0.02), backend="go-avx2", workers=4)
ifu.available_backends()  # この CPU で使えるもの
```

存在しない・CPU が対応しないバックエンドを指定すると `BackendUnavailableError` になります（黙って別のバックエンドに切り替えません）。

## バックエンドと実行時間

640×480、30 反復（収束判定なし）、ウォームアップ 1 回＋5 回の中央値、4 ワーカー、Intel Xeon（AVX-512 対応）4 vCPU、コミット 9c9b063 のクリーンな作業ツリーで計測。
詳細は [docs/benchmark.md](docs/benchmark.md)、Go のマイクロベンチは [docs/benchmark_go.txt](docs/benchmark_go.txt)。

| backend | 加える最適化 | 時間 [s] | NumPy 比 |
| :--- | :--- | ---: | ---: |
| `numpy` | 参照実装（float64、pocketfft の rfft2） | 2.024 | 1.00× |
| `go-naive` | Go float64、complex128 の行・列 FFT、1 スレッド | 9.358 | 0.22× |
| `go-parallel` | ＋ goroutine 並列化 | 2.628 | 0.77× |
| `go-soa64` | ＋ SoA 配置、バッチ Stockham FFT、実画像 2 枚を 1 回の複素 FFT に詰める、キャッシュブロッキング | 1.085 | 1.86× |
| `go-soa32` | ＋ float32 | 0.983 | 2.06× |
| `go-avx2` | ＋ AVX2/FMA アセンブリ（radix-2/4 専用と汎用 radix-r） | 0.392 | 5.16× |
| `go-avx512` | ＋ AVX-512F アセンブリ | 0.406 | 4.99× |

このマシンでは AVX-512 は AVX2 より速くなりませんでした。共有 VM のため実行ごとに ±20% 程度ぶれます。

## 精度（正解付き合成データ）

固定した 12 シーン（256×256）で、反射率の si-MSE が「一定シェーディング」と「輝度シェーディング」の両ベースラインより小さかったのは 7 シーン。
中央値は本手法 0.0043、ベースライン 0.0106 / 0.0086。白飛び（露出 ×1.5〜×3 でクリップ）では誤差が単調に悪化します。
詳細と図はノートブック、数値は [docs/synthetic_eval.json](docs/synthetic_eval.json)。
CGIntrinsics の 4 枚では、反射率の si-MSE で 3 枚が両ベースラインより良い結果でした（ノートブック §10）。

## 論文から読み取れない点の扱い

式の誤植と思われる点（Eq. 9 の符号、Eq. 11 の分母）、1 チャンネルの S と RGB の比の扱い、初期値、境界条件、
float32 でも崩れない R 更新の等価変形は [docs/algorithm.md](docs/algorithm.md) にまとめています。

## 構成

```
go/fft        スカラー complex128 FFT（mixed radix 2/3/4/5/7 + Bluestein）
go/simd       複素バタフライ核（汎用 Go / AVX2+FMA / AVX-512F のアセンブリ）
go/vfft       SoA バッチ FFT、転置、2D の (a + bL) x = f ソルバ
go/decomp     ADMM ソルバと 6 バックエンド
go/capi       C ABI（-buildmode=c-shared）
src/intrinsic_decomp  Python パッケージ（api, reference, metrics, synthetic, baselines, images, enhance）
tests/        pytest、benchmarks/ ベンチと合成評価、scripts/ データセット取得、notebooks/ ノートブック
```

## よく使うコマンド

```bash
just test        # go test ./... と pytest
just lint        # ruff check / ruff format --check / go vet / gofmt
just bench       # docs/benchmark.{json,md,png}
just bench-go    # docs/benchmark_go.txt
just eval        # docs/synthetic_eval.json
just notebook    # ノートブックを作り直して実行
just pdf         # docs/intrinsic_fu_demo.pdf
just fetch-dataset '<regex>' 8   # CGIntrinsics（CC BY 4.0）から追加で数枚取得（tmp/ に保存）
```

## 画像とデータのライセンス

例に使う写真は scikit-image 同梱の CC0 / パブリックドメインのもので、リポジトリには複製していません。CGIntrinsics の 4 枚は CC BY 4.0 で、帰属表示付きで同梱しています（[data/SOURCES.md](data/SOURCES.md)）。

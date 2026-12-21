# 構成と設計（複数手法に対応した版）

このパッケージは、RGB 画像 `I`（[0, 1]）を反射率 `R`（RGB）とシェーディング／照明 `S`（1 チャンネル）に `I ≈ R × S` で分ける**変分法の分解手法を複数**持ちます。
手法は Go のパッケージ 1 つと Python のモジュール 1 つで完結し、C API・Python の公開 API・低照度強調・評価スクリプトは個々の手法を知りません。

| 手法名 | 論文 | 分解する量 | Go バックエンド |
| :--- | :--- | :--- | :--- |
| `fu2019` | Fu, Zhang, Xiao, ICME 2019 | RGB → R（RGB）と S（灰色、`I ≤ S`） | `go-naive` `go-parallel` `go-soa64` `go-soa32` `go-avx2` `go-avx512` |
| `star2020` | Xu et al., STAR, IEEE TIP 2020 | HSV の V → 照明 L と反射率 R_v | `go` |
| `jiep2017` | Cai et al., JieP, ICCV 2017 | HSV の V → 照明 L と反射率 R_v | `go` |

どの手法も NumPy 参照実装（バックエンド `numpy`）を持ち、Go 版はそれとの一致をテストしています（`tests/test_backend_parity.py`）。

## 層と依存の向き

```
Python 利用者 ──► intrinsic_decomp.api.decompose(image, method, params=, backend=, workers=)
                     │  依存するのは core.Method（抽象）と registry だけ
                     ├─► registry ──► methods/fu2019.py, star2020.py, jiep2017.py（各手法: Params・NumPy 参照・パラメータ配列の並び）
                     │                    └─► ops.py（共通の数値部品）, methods/_retinex.py（V チャンネル系の共通部品）
                     └─► _native（ctypes、手法名とパラメータ配列を渡すだけ）
                              │
                              ▼  libintrinsicdecomp.so（C API: idc_*）
go/capi ──► method.Registry ──► method.Method（インターフェース）
                                   ├─ methods/fu2019  ──► vfft, simd, fft, par（FFT 系の最適化部品）
                                   ├─ methods/star2020 ─┐
                                   └─ methods/jiep2017 ─┴► imgops（勾配・3×3 フィルタ・重み付きラプラシアン・並列 PCG）, methods/internal/retinex

enhance.relight(分解) ──► R と S だけ（手法を知らない）
```

## SOLID / KISS / DRY との対応

- **単一責任:** 画像の検証は `core.as_float_image`（Python）と `method.ValidateImage`（Go）の 1 か所ずつ。バックエンドの解決は `api.py` だけ、ctypes は `_native.py` だけ。各手法のモジュールは「パラメータの型と検証」「NumPy 参照」「Go に渡す配列の並び」だけを持つ。
- **開放閉鎖:** 手法の追加で `api.py`、`_native.py`、`go/capi/main.go`、`enhance.py`、評価スクリプトは変えない（下の手順）。
- **リスコフの置換:** 3 手法とも同じ `Decomposition`（R, S, 反復数, 収束, 履歴, バックエンド, ワーカー数）を返すので、`enhance.relight` や評価スクリプトは手法を区別せずに使える。
- **インターフェース分離:** Go の `method.Method` は 6 メソッドだけ（名前、パラメータ数、履歴の列名、バックエンド一覧、利用可否、分解）。
- **依存性逆転:** `api` と `capi` は具体的な手法ではなく抽象（`core.Method` / `method.Method`）とレジストリに依存する。Go のレジストリは `init()` の暗黙登録ではなく `go/capi/registry.go` で明示的に組み立てる。
- **KISS:** 新手法の Go 実装は float64・goroutine 並列の 1 系統（`go`）。STAR と JieP は空間的に変わる重みの線形方程式を解くため FFT で対角化できず、Fu 用の FFT/AVX 部品は使えない。行単位の並列化と融合ステンシルの PCG に絞った。
- **DRY:** STAR と JieP は重み付きラプラシアンと PCG（`imgops` / `ops.py`）、交互更新と停止則と RGB 出力（`methods/internal/retinex` / `methods/_retinex.py`）を共有する。Go のパラメータ検証は `method.NonNegative/Positive/IntParam/FirstError` を共有する。

## 決定性

Go の内積・ノルムは行ごとの部分和を固定順に足すので、ワーカー数を変えても結果はビット単位で同じです（`TestPCGIsIndependentOfWorkers`、各手法の `TestWorkersDoNotChangeTheResult`）。
NumPy 参照との差は STAR・JieP で平均 1e-16 程度、Fu の float64 系で 1e-14 程度、float32 系で 1e-6 程度です。

## 手法を追加する手順

STAR と JieP を足したコミット 0869030 では、`api.py`・`_native.py`・`go/capi/main.go`・`enhance.py` を変えていません。手法ごとの変更は下の 1〜5 に収まっています。同じコミットで、2 手法が共有する部品（`go/methods/internal/retinex`、`methods/_retinex.py`、`method` パッケージの検証補助）と、公開名を `methods.__all__` から自動で出す `__init__.py` の変更を一度だけ入れました（以後の追加では不要）。

1. **Go:** `go/methods/<name>/` に `method.Method` を実装するパッケージを作る（パラメータ配列の並びを doc コメントに書く）。
2. **Go:** `go/capi/registry.go` の一覧に 1 行足す。
3. **Python:** `src/intrinsic_decomp/methods/<name>.py` に `Params`（`core.ParamsBase` を継承した frozen dataclass と `validate()`）、NumPy 参照、`core.Method` のサブクラス（`name`, `params_type`, `history_names`, `auto_order`, `reference`, `native_params`, `max_history`）を書く。
4. **Python:** `methods/__init__.py` で import して `register(...)` し、`__all__` に Params を足す（トップレベルの `intrinsic_decomp.<Name>Params` にも自動で出る）。
5. **テスト:** `tests/test_<name>.py` と、`tests/test_backend_parity.py` の表に `(手法, バックエンド)` を 1 行。表に無い Go バックエンドがあると `test_every_go_backend_is_covered` が落ちるので、追加漏れに気づける。`tests/test_native.py` が Go と Python のパラメータ数・履歴の列名の一致を確かめる。

それ以外（C API、ctypes、`decompose`、低照度強調、`benchmarks/eval_lowlight.py`、`benchmarks/bench_methods.py`）は `method_names()` を回すので変更不要です。

## C API（`libintrinsicdecomp.so`）

| 関数 | 内容 |
| :--- | :--- |
| `idc_version()` | ABI のバージョン（Python パッケージと同じ） |
| `idc_last_error()` | 直前のエラー文 |
| `idc_method_names()` | 登録された手法（カンマ区切り） |
| `idc_method_info(method, *nparams, *nhist)` | パラメータ配列の長さと履歴の列数 |
| `idc_backends(method)`, `idc_history_names(method)` | バックエンド名、履歴の列名（カンマ区切り） |
| `idc_backend_available(method, backend)` | この CPU で動くか（動かない理由は `idc_last_error`） |
| `idc_decompose(method, backend, workers, img, h, w, params, nparams, r_out, s_out, hist_out, hist_cap, info_out)` | 分解。`hist_out` は列ごとに `hist_cap` 個、`info_out` は反復数・収束・使ったワーカー数 |

未知の手法・バックエンド、長さの違うパラメータ配列、範囲外の値はすべてエラーで返し、別の手法やバックエンドに黙って切り替えることはしません。

# 作業計画書 兼 記録書: Fu et al. (ICME 2019) 内在画像分解の Go コア＋Python パッケージ実装

---

**日付：** `2026年12月21日`（JST, 作成開始 2026-12-21 16:33:00 JST+0900）
**作業ディレクトリ・リポジトリ:** `/home/claude/intrinsic_image_fu_sandbox`（Git リポジトリ。リモート `https://github.com/yuki-inaho/intrinsic_image_fu_sandbox`。作成時点でコミット 0 件の空リポジトリ、既定ブランチ未作成）
**作業者：** `Claude Code (Claude Opus 5.5)`。コミットの著者・コミッターは作業環境の実効値 `Claude <noreply@anthropic.com>`（`git var GIT_AUTHOR_IDENT` で確認済み）、末尾に `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>` を付ける。
**入力資料:** 論文 PDF `Gang Fu, Qing Zhang, Chunxia Xiao, "Towards High-Quality Intrinsic Images in the Wild", ICME 2019`（利用者がアップロード。作業用コピー `/home/user/paper/paper.pdf`、テキスト抽出 `/home/user/paper/paper.txt`）。
**使用スキル（利用者指定）:** `write-workdoc-uv`（本書の作成）→ `review-written-workdoc`（本書のレビューと修正）→ `start-work-with-docs`（本書を正本として DoD まで逐次実行）→ `check-finished-workdoc`（完了照合）。スキル定義は利用者の別リポジトリ `yuki-inaho/force-feedback-yubi-sandbox` の `skills/` にあり、本リポジトリには複製しない（利用者の指示外のため）。

---

## 1. 作業目的

本日の作業は、以下の目標を達成するために実施します。

*   **目標1:** 論文の L0 反射率スパース項＋シェーディング平滑項＋絶対スケール項のエネルギー（Eq. 2–7）を、論文どおりの ADMM＋FFT ソルバ（Eq. 8–14）で解く実装を、**Go 言語のコア＋Python ラッパー**のパッケージとして作る。
*   **目標2:** 合成画像（正解あり）・白飛び（露出オーバー/クリップ）画像・フリーライセンスの自然画像で実際に動かす Jupyter ノートブックを作り、実行済みノートブックを **PDF にレンダリング**して動作を確認する。テストコードも用意する。
*   **目標3:** CPU 上の実行時間を、複数の最適化手法（goroutine 並列化、SoA 配置＋バッチ化 FFT、float32 化、実数ペア詰め込み、AVX2/FMA・AVX-512 アセンブリ）で最適化し、相互にベンチマーク比較する。
*   **目標4:** 関連論文を読み、使いやすいライセンスで公開されたデータセットがあれば数枚を選定して例題として適用する。
*   **目標5:** 共有リポジトリへ逐次コミット＆プッシュする。`.gitignore` で `tmp/` を無視する。

### 1.1 ゴール要求分析

*   **ユーザーの直観的・直截的な目的:** 「この論文の手法を、自分で動かして確かめられる・速い・テストされた Python パッケージ（中身は Go）として手元に置きたい。合成・白飛び・自然画像での挙動がノートブック（と PDF）で一目で分かり、どの高速化がどれだけ効くかも分かる状態にしたい。」
*   **明示要求（利用者メッセージ 2026-12-21 16:26 JST と 16:28 JST より分解）:**
    1. 論文手法の実装: Python ＋ Go。Go を Python ラッパーで包む。（TR-1）
    2. Jupyter ノートブック: 人工的な生成画像、白飛び画像、ある程度リアリスティックな画像（自然のフリーライセンス画像を取ってきてもよい）。（TR-3, TR-4, TR-5）
    3. ノートブックをレンダリングした PDF を生成し、ちゃんと動くことを確認。（TR-9）
    4. テストコードを用意。（TR-7）
    5. CPU 上で実行時間最適化。最適化方法をいくつか用意（AVX 命令など）。（TR-8）
    6. 共有リポジトリ `yuki-inaho/intrinsic_image_fu_sandbox` に逐次コミット＆プッシュ。（TR-10）
    7. `.gitignore` を用意し `tmp/` ディレクトリを無視。（TR-10）
    8. 作業書スキルで作業書を作り、レビュースキルで直し、start-work スキルで DoD を満たすまで止まらず作業。（TR-11）
    9. 関連論文を読み、ライセンス的に使いやすいデータセットがあれば数枚選んで例題的に適用。（TR-6）
*   **暗黙制約:**
    *   uv 環境（`uv sync`, `uv run pytest`, `uv run ruff`）と `justfile` を標準経路にする。
    *   暗黙 fallback 禁止: 要求されたバックエンド（例 `go-avx512`）が CPU 非対応・ライブラリ未ビルドなら**明示エラー**にする。`backend="auto"` は「利用可能な最速を選び、選んだ名前を結果に返す」と仕様として明記した上でのみ使う。
    *   TDD（t-wada 流）: テストを先に書いて失敗を確認し、実装後に成功へ変わることを記録する。
    *   DRY/KISS/SOLID。監査可能性（本書の作業記録、Trace ID、コマンドと結果）。
    *   画像の出典とライセンスを必ず記録する（`data/SOURCES.md`）。ライセンスが確認できないデータはリポジトリへ入れない。
    *   ネットワークは許可ホスト制（エージェントプロキシ）。`opensurfaces.cs.cornell.edu` と `intrinsic.cs.cornell.edu` は DNS 解決不可、`www.cs.cornell.edu` はプロキシが拒否（2026-12-21 調査時）。PyPI・GitHub・`proxy.golang.org` は利用可。許可されていないホストを試し続けない。
    *   ノートブックとレポートは日本語（利用者は日本語話者）。コード・識別子・コミットメッセージは英語。
*   **非ゴール:**
    *   論文の IIW/SAW ベンチマーク数値（WHDR 19.20%, AP 98.80%）の再現。データセットがこのセッションから取得できないため（TR-6 参照）。WHDR の**計算関数**は実装し合成判定でテストする。
    *   GPU 実装、学習ベース手法（論文の手法は学習を使わないため不要）。
    *   論文の補足資料（supplementary）にのみある詳細の推測による追加。不明点は「解釈」として §2 設計方針に明記する。
    *   PyPI への公開、Windows/macOS ビルド対応（Linux x86-64 のみ。arm64 などは汎用 Go カーネルでビルドできる構成にはするが検証しない）。
*   **成功条件（客観判定）:**
    *   SC-1: `uv run pytest -q` と `cd go && go test ./...` が全件成功。
    *   SC-2: 全 Go バックエンドが NumPy 参照実装と一致（float64 系: R/S の平均絶対差 ≤ 1e-6、float32 系: ≤ 2e-3。固定の 3 種のテスト画像で）。
    *   SC-3: 合成正解データ（§2 で固定した 12 シーン）で、本手法の反射率・シェーディングの si-MSE が 2 つのベースライン（「一定シェーディング」「輝度＝シェーディング」）の両方より小さいシーンが過半数（要求ではなく提案目標。結果は未達でも隠さず記録）。
    *   SC-4: ベンチマーク表（`docs/benchmark.md`, `docs/benchmark.json`）に 7 バックエンド以上の実測時間が、同一入力・同一反復回数・ウォームアップ 1 回・反復 5 回の中央値で載っている。最速 Go バックエンドが NumPy 参照より 5 倍以上速い（提案目標）。
    *   SC-5: 実行済みノートブック `notebooks/intrinsic_fu_demo.ipynb` がエラーなしで最後まで実行され、`docs/intrinsic_fu_demo.pdf` が生成されている（PDF のページ数 ≥ 10、各節の図が含まれる）。
    *   SC-6: リモート `origin/main` に本作業のコミットが複数回に分けて push されている。`.gitignore` に `tmp/` がある。
    *   SC-7: データセット調査表（`docs/datasets.md`）がライセンス・取得可否・判断理由付きで存在する。使いやすいライセンスのデータセットから数枚を適用できた場合はノートブックに結果があり、取得不能なら停止条件として記録し利用者に判断を求める。
*   **リスクと前提:**
    *   R-1: 論文の式に誤植がある（Eq. 9 の `Y = X − ∇R` の符号、Eq. 11 分母の `R^{k-1}`、Eq. 14 の 3 チャンネル平均の扱い）。→ §2 の解釈で固定し、`docs/algorithm.md` に明記。
    *   R-2: L0 のハード閾値は不連続なので、float32 と float64 で閾値判定が数画素だけ反転し得る。→ 一致判定を平均絶対差で行う（SC-2）。
    *   R-3: AVX-512 を持たない CPU では `go-avx512` を使えない。→ 明示エラー＋テストは `skip`（理由付き）。本環境の CPU は AVX2/FMA/AVX-512F を持つ（`/proc/cpuinfo` 確認済み）。
    *   R-4: Jupyter→PDF に LaTeX（xelatex）が必要。日本語は xeCJK＋Noto CJK フォントを使う。→ apt で `texlive-xetex texlive-lang-japanese fonts-noto-cjk` を導入済み（2026-12-21 07:3x UTC）。
    *   R-5: データセットホストがプロキシで拒否される（TR-6）。

### 1.2 サブゴール構造

| ID | サブゴール | 目的との対応 | 成果物 | 検証方法 |
| :--- | :--- | :--- | :--- | :--- |
| SG-1 | 論文の式・パラメータ・解釈の確定、ツール・依存・データ調査 | 目標1, 目標4 | 本書 §2 設計方針、`docs/algorithm.md`、`docs/datasets.md` | 手順 1–6 の確認項目 |
| SG-2 | Go の FFT 基盤（スカラー版・バッチ SoA 版・SIMD カーネル） | 目標1, 目標3 | `go/fft`, `go/vfft`, `go/simd` | `go test ./...`（素朴 DFT との一致） |
| SG-3 | Go の分解ソルバ（7 バックエンド）と C API | 目標1, 目標3 | `go/decomp`, `go/capi`, `src/intrinsic_fu/_lib/libintrinsicfu.so` | `go test`, ctypes 呼び出しテスト |
| SG-4 | Python パッケージ（参照実装・ラッパー・評価指標・合成画像・自然画像・応用） | 目標1, 目標2 | `src/intrinsic_fu/*.py`, `tests/*.py` | `uv run pytest -q` |
| SG-5 | 最適化の比較ベンチマーク | 目標3 | `benchmarks/bench.py`, `docs/benchmark.md/json/png` | SC-4 |
| SG-6 | ノートブックと PDF | 目標2 | `notebooks/intrinsic_fu_demo.ipynb`, `docs/intrinsic_fu_demo.pdf` | SC-5 |
| SG-7 | データセット適用（取得可能な場合）または停止条件の記録 | 目標4 | `scripts/fetch_dataset_samples.py`, `docs/datasets.md` | SC-7 |
| SG-8 | 逐次コミット＆プッシュ、作業記録、完了照合 | 目標5, TR-11 | Git 履歴、本書 §7・§8 | `git log origin/main`, check-finished-workdoc |

### 1.3 トレーサビリティ方針

| Trace ID | 要求・制約 | 対応する作業要素 | 証跡 |
| :--- | :--- | :--- | :--- |
| TR-1 | 論文手法を Go コア＋Python ラッパーで実装 | 手順 8–17 | `go/decomp`, `src/intrinsic_fu/api.py`, テスト結果 |
| TR-2 | 参照実装との数値一致（実装の正しさ） | 手順 16, 17, 29 | `tests/test_backend_parity.py` の結果 |
| TR-3 | 合成生成画像での動作と精度 | 手順 19, 25, 26, 31 | ノートブック §3, `docs/synthetic_eval.json` |
| TR-4 | 白飛び画像での挙動 | 手順 19, 25, 26 | ノートブック §4 |
| TR-5 | フリーライセンス自然画像＋出典・ライセンス記録 | 手順 5, 20, 26 | `data/SOURCES.md`, ノートブック §5 |
| TR-6 | 関連論文・データセット調査と数枚適用 | 手順 4, 22, 26 | `docs/datasets.md`, 作業記録 |
| TR-7 | テストコード | 手順 8–22, 24–26, 29, 30 | `go test`, `pytest` 出力 |
| TR-8 | CPU 実行時間最適化（複数手法）と比較 | 手順 9–13, 24, 31 | `docs/benchmark.*` |
| TR-9 | ノートブック実行と PDF 化 | 手順 26, 27 | `docs/intrinsic_fu_demo.pdf` |
| TR-10 | 逐次 commit & push、`.gitignore` で `tmp/` 無視 | 手順 7, 15, 23, 28, 32 | `git log`, `git ls-remote` |
| TR-11 | 作業書スキル運用（作成→レビュー→逐次実行→完了照合） | 本書全体, 手順 32 | 本書 §7 作業記録, §8 |
| TR-12 | 暗黙 fallback 禁止 | 手順 13, 17 | `tests/test_native.py::test_unavailable_backend_raises` |

---

## 2. 作業内容

### 設計方針（調査結果に基づく。実装はこの節に従う）

#### 2.1 アルゴリズム（論文 §3 の式と本実装での解釈）

入力 `I`（H×W×3, float, [0,1]）。出力: 反射率 `R`（H×W×3）、シェーディング `S`（H×W、単一チャンネル、白色光仮定）。

エネルギー（Eq. 7）: `||I − R×S||² + λs||∇S||² + λa||S − s̄||² + λr{||G||₀ + μ||∇R − G + X||²}`, s.t. `I ≤ S`。

勾配演算子 `∇x, ∇y` は**周期境界の前進差分**（`(∇x R)[i,j] = R[i,(j+1) mod W] − R[i,j]`）。FFT で対角化されるため（Matlab の `psf2otf([1,-1])` と同じ固有値 `|F(∇x)|²(u) = 2 − 2cos(2πu/W)`）。

反復 k = 1, 2, …（初期値 `R⁰ = I`, `X⁰ = 0`, `μ⁰ = 1`, `S⁰ = 1`（全画素 1。`R⁰ = I` と整合し `I ≤ S` を満たす。論文に記載なし→**解釈**））:

1. **G 更新（Eq. 8–9）:** `Y = ∇R^{k−1} + X^{k−1}`（論文の `X − ∇R` は符号の誤植と解釈。Eq. 8 の最小化解は `∇R + X` の閾値処理）。画素 p ごとに `Σ_{c∈RGB} Σ_{d∈{x,y}} Y_{c,d,p}² ≤ 1/μ^{k−1}` なら `G_p = 0`、そうでなければ `G_p = Y_p`（"for a pixel p" に従い、チャンネルと方向をまとめた画素単位の判定。Xu et al. 2011 の L0 平滑化と同じ）。
   *   アブレーション用 `sparsity` オプション: `"l0"`（既定・論文）、`"l1"`（成分ごとソフト閾値 `1/(2μ)`）、`"l2"`（`G = μY/(1+μ)`）。論文 Table 1 の「L1/L2 に置換」に対応。
2. **R 更新（Eq. 10–11）:** チャンネルごとに `R = F⁻¹[ F(I/(S^{k−1}+σ) + λr μ^{k−1} Σ_d ∇dᵀ(G_d − X_d^{k−1})) / (1 + λr μ^{k−1} Σ_d |F(∇d)|²) ]`。Φ を空間領域の発散（随伴前進差分）で計算する（周期境界下で Eq. 11 と厳密に等価）。論文 Eq. 11 分母の `R^{k−1}` は誤植と解釈して除く（分母は Eq. 10 の正規方程式の固有値）。
3. **X 更新（Eq. 12）:** `X^k = X^{k−1} + ∇R^k − G^k`。
4. **μ 更新:** `μ^k = 2 μ^{k−1}`（上限なし。論文どおり）。
5. **S 更新（Eq. 13–14）:** `S = F⁻¹[ F(λa s̄ + mean_c(I_c/(R_c^k+σ))) / (1 + λa + λs Σ_d |F(∇d)|²) ]`。S は 1 チャンネルなので、3 チャンネルのデータ項 `Σ_c ||S − I_c/R_c||²` の正規方程式を論文の係数 `F(U)=1` に合わせて**チャンネル平均**で表す（解釈）。その後 `S = max(S, max_c I_c)`（`I ≤ S` の射影。S は単一チャンネルなので RGB の最大値で制約）。
6. **停止:** `εR = ||R^k − R^{k−1}|| / ||R^{k−1}|| ≤ ε1` かつ `εS = ||S^k − S^{k−1}|| / ||S^{k−1}|| ≤ ε2`、または `k = max_iter`（安全上限。論文に記載なし→**追加パラメータ**。既定 100、到達したら結果情報 `converged=False` を返し隠さない）。

パラメータ既定値（論文 §3.4）: `λr = 0.001, λs = 0.01, λa = 0.06, s̄ = 0.5, μ⁰ = 1, ε1 = ε2 = 0.001, σ = 1e-4`。

応用（論文 §4.3）: 低照度強調 `S' = S^{1/γ}`（γ = 2.2）、`R' = I / S'`。

#### 2.2 パッケージ構成

```
intrinsic_image_fu_sandbox/
├── .gitignore              # tmp/, .venv/, __pycache__/, *.so, build 生成物
├── README.md               # 概要・インストール・使い方・ベンチ結果の要約
├── justfile                # build / test / bench / notebook / pdf / lint
├── pyproject.toml          # hatchling + カスタムビルドフック（go build）
├── hatch_build.py          # wheel/editable ビルド時に Go 共有ライブラリを作る
├── uv.lock
├── go/                     # Go モジュール github.com/yuki-inaho/intrinsic_image_fu_sandbox/go
│   ├── go.mod
│   ├── fft/                # スカラー complex128 FFT（mixed radix 2/3/4/5/7 + Bluestein）
│   ├── vfft/               # SoA バッチ FFT（行をベクトルとして扱う Stockham、float32/float64 ジェネリクス）
│   ├── simd/               # ベクトルカーネル: 汎用 Go / AVX2+FMA / AVX-512（Go アセンブリ）
│   ├── decomp/             # 分解ソルバ本体と 7 バックエンド
│   └── capi/               # cgo エクスポート（package main, -buildmode=c-shared）
├── src/intrinsic_fu/
│   ├── __init__.py
│   ├── _native.py          # ctypes ローダ（未ビルドなら明示エラー）
│   ├── api.py              # decompose(), Params, DecompositionResult
│   ├── reference.py        # NumPy 参照実装（式どおり、float64）
│   ├── metrics.py          # si-MSE, LMSE, WHDR
│   ├── synthetic.py        # 正解付き合成シーン生成、露出オーバー/クリップ生成
│   ├── images.py           # フリーライセンス自然画像の読込とライセンス情報
│   ├── baselines.py        # 比較用ベースライン（一定シェーディング、輝度シェーディング）
│   └── enhance.py          # 低照度強調
├── tests/                  # pytest（test_reference, test_native, test_backend_parity, test_metrics, test_synthetic,
│                           #  test_images, test_enhance, test_fetch_dataset, test_bench_smoke, test_eval_smoke, test_notebook_outputs）
├── benchmarks/bench.py     # バックエンド比較（docs/benchmark.*）
├── benchmarks/eval_synthetic.py  # 合成正解データ・白飛び・アブレーション評価（docs/synthetic_eval.json）
├── scripts/fetch_dataset_samples.py  # データセットから数枚をHTTP Rangeで取得（ホスト許可時）
├── notebooks/intrinsic_fu_demo.ipynb
├── notebooks/latex/        # PDF 用の nbconvert テンプレート（xeCJK）
├── data/SOURCES.md         # 画像の出典・ライセンス
├── docs/                   # algorithm.md, datasets.md, benchmark.*, intrinsic_fu_demo.pdf
└── temp/                   # 本作業書（write-workdoc-uv の規約どおり temp/。.gitignore 対象は tmp/ のみ）
```

`tmp/` は利用者指示どおり `.gitignore` で無視する一時作業場所。作業書は `write-workdoc-uv` スキルの規約で `temp/` に置き、監査のためコミットする（`yuki-inaho/force-feedback-yubi-sandbox` でも `temp/workdoc_*.md` をコミットしている前例に合わせる）。

#### 2.3 バックエンド（最適化手法）一覧

| 名前 | 精度 | データ配置 | FFT | 並列 | SIMD | 位置づけ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `numpy` | f64 | NumPy 配列 | `numpy.fft.fft2`（pocketfft） | なし | NumPy 内部 | 参照実装・比較基準 |
| `go-naive` | f64 | AoS complex128 | `go/fft` を行→列（列は一時バッファへ集めて）| 1 スレッド | なし | Go 素朴版 |
| `go-parallel` | f64 | AoS complex128 | 同上 | goroutine（行・列・要素演算を分割） | なし | 並列化の効果 |
| `go-soa64` | f64 | SoA（実部・虚部の別平面） | `go/vfft` バッチ Stockham＋転置、実数 2 枚を 1 複素数に詰める | goroutine | なし（汎用 Go カーネル） | 配置とアルゴリズムの効果 |
| `go-soa32` | f32 | SoA | 同上 | goroutine | なし | float32 化の効果 |
| `go-avx2` | f32 | SoA | 同上 | goroutine | AVX2+FMA アセンブリ | SIMD の効果 |
| `go-avx512` | f32 | SoA | 同上 | goroutine | AVX-512F アセンブリ | 幅 16 SIMD の効果 |

`auto` = CPU が対応する中で `go-avx512` > `go-avx2` > `go-soa32` の順に選び、結果情報に選択名を返す（仕様として明示。黙って別経路へ逃げる fallback ではない）。

実数ペア詰め込み: R 更新の 3 チャンネルは (R,G) と (B, 0) の 2 回の複素 FFT 往復、S 更新は 1 回。カーネル（分母）は実数かつ偶関数なので `F⁻¹(K·F(a + i b)) = (K*a) + i (K*b)` が厳密に成り立つ。

#### 2.4 評価の固定条件（チューニング前に固定）

*   合成正解データ: `intrinsic_fu.synthetic.make_scene(seed, kind)` で `seed = 0..11`、`kind` は `"patches"`（ボロノイ状の区分定数反射率）と `"stripes_text"`（縞＋文字状パターン）を seed の偶奇で交互、サイズ 256×256、シェーディングは高さ場の Lambert 陰影（光源方向は seed から決定）、照明は白色、正解の `I = R×S` を [0,1] にクリップしない版（白飛びなし）。
*   指標: スケール不変 MSE（si-MSE, Grosse et al. 2009）と LMSE（窓 20、ステップ 10）。反射率は 3 チャンネル、シェーディングは 1 チャンネル。
*   ベースライン: B1「一定シェーディング」(`S = 画像全体の最大値`（定数。`I ≤ S` を満たすため。si-MSE はスケール不変なので定数の値は結果に影響しない。手順19で `S = s̄` から修正）, `R = I/S`)、B2「輝度シェーディング」(`S = max(輝度, max_c I)`, `R = I/S`)。
*   アブレーション（論文 Table 1 相当、5 種）: A1「fr なし」(`λr = 0`)、A2「L0→L1」(`sparsity="l1"`)、A3「L0→L2」(`sparsity="l2"`)、A4「fs なし」(`λs = 0`)、A5「fa なし」(`λa = 0`)。他のパラメータは既定値のまま。
*   SC-3 の判定式: シーンごとに `siMSE_R(本手法) < min(siMSE_R(B1), siMSE_R(B2))` を満たすシーン数 ≥ 7（12 シーン中）。シェーディングの si-MSE も同様に数えて併記する（判定には反射率のみ使う）。
*   白飛び実験: 同じシーンを露出倍率 `{1.0, 1.5, 2.0, 3.0}` で明るくして [0,1] にクリップし、クリップ画素の割合と指標を記録。加えて鏡面ハイライト（Blinn-Phong、白色、shininess 300、強度 1.0）を足してクリップした版も評価する（手順19で追加）。
*   ベンチマーク: 入力は合成シーン seed=0 を 640×480 に生成、`max_iter = 30` で停止判定を無効化（`eps = 0`）し全バックエンドで反復回数を揃える。ウォームアップ 1 回の後 5 回の中央値。スレッド数 4（`nproc = 4`）、加えて最速バックエンドでスレッド数 1/2/4 のスケーリング。計時は Python 側の `time.perf_counter` で `decompose()` 全体（入出力変換を含む）。ハードウェア: Intel Xeon（AVX-512 対応）4 vCPU, 15 GB RAM。

#### 2.5 データセット調査（手順 5 で確定済みの内容を `docs/datasets.md` に転記する）

| データセット | 内容 | ライセンス（確認元） | このセッションからの取得 | 判断 |
| :--- | :--- | :--- | :--- | :--- |
| IIW (Bell et al. 2014) | 実写 5,230 枚＋反射率の相対判定（WHDR 用）。論文の評価に使用 | 写真は OpenSurfaces 由来（Flickr）。データセット全体のライセンス表記はアクセスできた範囲で確認できず | 不可（`opensurfaces.cs.cornell.edu`, `intrinsic.cs.cornell.edu` が DNS 解決不可） | 使わない |
| SAW (Kovacs et al. 2017) | シェーディング注釈。論文の評価に使用 | 確認できず | 不可（同上） | 使わない |
| CGIntrinsics (Li & Snavely 2018) | レンダリング画像＋正解反射率 | **CC BY 4.0**（`research.cs.cornell.edu/cgintrinsics` のページ記載） | 不可（`www.cs.cornell.edu` をプロキシが拒否） | **候補**。ホストが許可されれば `scripts/fetch_dataset_samples.py` で数枚だけ取得して適用 |
| MIT Intrinsic Images (Grosse et al. 2009) | 物体 20 個の正解分解 | 明示なし（`cs.toronto.edu/~rgrosse/intrinsic`） | 未試行 | ライセンス不明のため使わない |
| MID Intrinsics (Careaga & Aksoy 2023) | MIT Multi-Illumination の反射率 | CC BY-NC-SA 4.0（非商用） | 未試行 | 非商用条件のため使わない（利用者は企業所属） |
| MAW (Wu et al. 2023) | 実測反射率 888 枚 | 確認できず | 未試行 | 使わない |
| Fu et al. 2019（本論文） | 独自データセットの公開なし | — | — | — |

自然画像（目標2）は scikit-image 同梱画像のうちパブリックドメインまたは CC0 と `skimage/data/README.txt` に明記されたものだけを使う（手順 6 で確定）。

### フェーズ 1: 調査・設計フェーズ (見積: 0.5h)

1.  **リポジトリ・ツールチェーン・CPU の確認：** `git status`, `go version`, `uv --version`, `just --version`, `xelatex --version`, `fc-list | grep "Noto Serif CJK JP"`, `/proc/cpuinfo` の `avx2 fma avx512f`。対応: SG-1 / TR-8, TR-9。
2.  **論文式の確定：** `/home/user/paper/paper.txt` の Eq. 2–14 と §3.4 を §2.1 と突き合わせる。対応: SG-1 / TR-1。
3.  **依存の確認：** Go の `golang.org/x/sys/cpu`、Python の numpy, matplotlib, scikit-image, nbconvert, nbclient, ipykernel, pytest, ruff が取得できるか。対応: SG-1。
4.  **データセットとライセンス確定：** §2.5 の表を最終化。対応: SG-1, SG-7 / TR-6。
5.  **自然画像のライセンス確定：** scikit-image の `data/README.txt` を読み、使う画像を選ぶ。対応: SG-1 / TR-5。

### フェーズ 2: メイン機能の実装 (見積: 5h)

1.  **スケルトン:** `.gitignore`, `README.md`, `justfile`, `pyproject.toml`, `hatch_build.py`, `go/go.mod` を作り、初回 push。対応: SG-8 / TR-10。
2.  **Go FFT 基盤:** `go/fft`（スカラー）, `go/simd`（汎用・AVX2・AVX-512 カーネル）, `go/vfft`（バッチ SoA Stockham, Bluestein, 転置, 2D 実数ペアフィルタ）。対応: SG-2 / TR-1, TR-8。
3.  **Go ソルバと C API:** `go/decomp`（7 バックエンドのうち Go の 6 つ）, `go/capi`。対応: SG-3 / TR-1, TR-12。
4.  **Python:** `reference.py`, `_native.py`, `api.py`, `metrics.py`, `synthetic.py`, `baselines.py`, `images.py`, `enhance.py`。対応: SG-4 / TR-1–TR-5。
5.  **ベンチマーク・データ取得スクリプト・ノートブック・PDF。** 対応: SG-5, SG-6, SG-7。

### フェーズ 3: テストと動作検証 (見積: 1h)

1.  **単体テスト:** `just test`（= `cd go && go test ./...` と `uv run pytest -q`）。対応: TR-7。
2.  **結合検証:** ノートブックの実行（`just notebook`）と PDF 化（`just pdf`）。対応: TR-9。
3.  **品質チェック:** `uv run ruff check .`, `uv run ruff format --check .`, `cd go && go vet ./... && gofmt -l .`。対応: TR-7。
4.  **成果判定:** SC-3（合成精度）と SC-4（速度）を `docs/synthetic_eval.json` と `docs/benchmark.json` から判定。対応: TR-3, TR-8。

---

## 3. 作業チェックリスト

*作業が完了したら `[ ]` を `[x]` に変更します。*
*コミット手順では、`git -C /home/claude/intrinsic_image_fu_sandbox add <対象パス>` で目的別に追加し、メッセージ末尾に `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>` を付け、`git -c push.negotiate=true push -u origin main` で push する。*

### フェーズ 1: 調査・設計フェーズ

### 手順 1: リポジトリとツールチェーンの状態確認
- [x] 🖐 **操作**: `git -C /home/claude/intrinsic_image_fu_sandbox status; go version; uv --version; just --version; xelatex --version | head -1; fc-list | grep -c "Noto Serif CJK JP"; grep -o -w -E 'avx2|fma|avx512f' /proc/cpuinfo | sort -u` を実行する。
- [x] 🔎 **確認**: 空リポジトリ（No commits yet）、Go ≥ 1.22、uv・just・xelatex が存在、Noto Serif CJK JP が 1 以上、CPU フラグに avx2・fma・avx512f が出る。
- [x] 🧪 **テスト**: 調査のため自動テストなし。各値を作業記録へ記録する。
- [x] 🛠 **エラー時対処**: xelatex や CJK フォントがない場合は `apt-get install -y texlive-xetex texlive-lang-japanese fonts-noto-cjk` を実行し記録する。Go が古い場合は停止条件として記録する。

### 手順 2: 論文の式と §2.1 の突き合わせ
- [x] 🖐 **操作**: `grep -n -E "Eqn|arg min|λ|µ|σ|S = max" /home/user/paper/paper.txt` で Eq. 2–14 と §3.4 を読み、§2.1 と 1 式ずつ照合する。
- [x] 🔎 **確認**: §2.1 の各式・既定値が論文と一致し、論文と違う箇所はすべて「解釈」または「追加パラメータ」と明記されている（Eq. 9 符号、Eq. 11 分母、Eq. 14 チャンネル平均、S⁰、max_iter）。
- [x] 🧪 **テスト**: 調査のため自動テストなし。手順 16 の参照実装テスト `tests/test_reference.py` がこの解釈を固定する。
- [x] 🛠 **エラー時対処**: 解釈が 2 通り以上あり結果に影響する場合は、既定を 1 つ選び、他方をオプションにはせず作業記録に「未検証の代替解釈」として残す。

### 手順 3: 依存の取得可否確認
- [x] 🖐 **操作**: `cd /tmp/gocheck && go get golang.org/x/sys/cpu@latest` と `uv pip install --dry-run --system numpy matplotlib scikit-image nbconvert nbclient ipykernel pytest ruff hatchling` を実行する。
- [x] 🔎 **確認**: どちらも解決エラーなし。
- [x] 🧪 **テスト**: 調査のため自動テストなし。
- [x] 🛠 **エラー時対処**: プロキシ 403 の場合はそのパッケージを使わない設計に変える（`x/sys/cpu` が取れなければ CPUID を Go アセンブリで自作する）。変更は §2 に追記する。

### 手順 4: データセットとライセンスの確定
- [x] 🖐 **操作**: §2.5 の表の各行について、確認元 URL と確認日時、取得可否（プロキシ応答）を作業記録へ記載する（新たな取得試行は行わない。既に 403/DNS 失敗を記録済みのホストは再試行しない）。
- [x] 🔎 **確認**: 「使う」「候補（ホスト許可待ち）」「使わない」の判断と理由が全行にある。
- [x] 🧪 **テスト**: 調査のため自動テストなし。
- [x] 🛠 **エラー時対処**: ライセンスが読めないデータは「使わない」に分類する（推測でライセンスを付けない）。

### 手順 5: 自然画像のライセンス確定
- [x] 🖐 **操作**: scikit-image を一時環境へ入れ（`uv run --with scikit-image python -c "import skimage, pathlib; print(pathlib.Path(skimage.__file__).parent/'data'/'README.txt')"`）、`README.txt` を読み、パブリックドメインまたは CC0 と明記された同梱画像（ネットワーク取得不要のもの）を選ぶ。
- [x] 🔎 **確認**: 3 枚以上を選び、各画像のファイル名・ライセンス・作者/出典を作業記録に記録した。
- [x] 🧪 **テスト**: 手順 20 の `tests/test_images.py::test_every_image_has_license` が後で固定する。
- [x] 🛠 **エラー時対処**: 3 枚に満たない場合は、PyPI 経由で取得できる別のパブリックドメイン画像を探し、見つからなければ枚数不足を記録して利用者に判断を求める。

### 手順 6: 設計の最終確認
- [x] 🖐 **操作**: §2.2–2.4 のファイル構成・バックエンド表・評価固定条件を読み直し、手順 7 以降の各手順とファイルが 1 対 1 に対応しているか確認する。
- [x] 🔎 **確認**: 対応漏れがない（あれば本書を修正してから進む）。
- [x] 🧪 **テスト**: 調査のため自動テストなし。
- [x] 🛠 **エラー時対処**: 漏れがあれば該当手順を本書に追加し、作業記録に追加理由を書く。

### フェーズ 2: メイン機能の実装

### 手順 7: リポジトリのスケルトン作成と初回 push
- [x] 🖐 **操作**: `.gitignore`（`tmp/`, `.venv/`, `__pycache__/`, `*.pyc`, `.pytest_cache/`, `.ruff_cache/`, `src/intrinsic_fu/_lib/`, `build/`, `dist/`, `.ipynb_checkpoints/`）、`README.md`、`justfile`、`pyproject.toml`、`hatch_build.py`、`go/go.mod` を作り、本書と一緒にコミットして `main` へ push する。
- [x] 🔎 **確認**: `git ls-remote origin main` がハッシュを返し、`git check-ignore tmp/x` が `tmp/x` を返す。
- [x] 🧪 **テスト**: `git check-ignore -v tmp/foo.txt` が `.gitignore` の `tmp/` 行を示す。
- [x] 🛠 **エラー時対処**: push が 403/権限エラーなら利用者にリポジトリ権限を確認する（勝手に別リポジトリへ push しない）。413 なら `push.negotiate=true` を付ける。

### 手順 8: Go スカラー FFT（`go/fft`）
- [x] 🖐 **操作**: 先に `go/fft/fft_test.go`（長さ 1–17, 31, 60, 64, 97, 100, 128, 243, 427, 480, 640 で素朴 DFT と比較、逆変換で恒等、ゼロ長は panic）を書いて失敗を確認し、`go/fft/fft.go`（2/3/4/5/7 の mixed-radix Stockham、それ以外の素因数を含む長さは Bluestein）を実装する。
- [x] 🔎 **確認**: 素朴 DFT との最大誤差 ≤ 1e-9·N（相対）。
- [x] 🧪 **テスト**: `cd go && go test ./fft/ -run . -v` が実装前に失敗（コンパイルエラー）、実装後に成功。
- [x] 🛠 **エラー時対処**: 特定の長さだけ失敗する場合は因数分解と各段の stride を表示するデバッグテストで原因段を特定する。

### 手順 9: SIMD カーネル（`go/simd`）
- [x] 🖐 **操作**: 先に `go/simd/kernels_test.go`（汎用版と AVX2 版・AVX-512 版の結果一致、長さ 0–67 の端数処理）を書き、`kernels.go`（汎用 float32/float64）、`kernels_amd64.go` + `avx2_amd64.s` + `avx512_amd64.s`（float32 の複素バタフライ radix-2/4、複素スカラー積和、複素スカラー積、実数スケール）を実装する。CPU 判定は `golang.org/x/sys/cpu`。
- [x] 🔎 **確認**: AVX2・AVX-512 版が汎用版と最大誤差 ≤ 1e-6（相対）で一致。非対応 CPU では該当テストを理由付きで skip。
- [x] 🧪 **テスト**: `cd go && go test ./simd/ -v` が実装前に失敗、実装後に成功。
- [x] 🛠 **エラー時対処**: アセンブリの引数オフセット誤りは `go vet ./simd/`（asmdecl）で検出する。SIGILL は CPU 判定漏れなので判定を追加する。

### 手順 10: バッチ SoA FFT（`go/vfft`）
- [x] 🖐 **操作**: 先に `go/vfft/vfft_test.go`（各長さ・レーン数で `go/fft` と一致、float32/float64、カーネル種別ごと、Bluestein 長を含む）を書き、`vfft.go`（行をベクトルとする Stockham, Bluestein, 汎用/AVX2/AVX-512 カーネルを切り替える `Kernels` インタフェース）を実装する。
- [x] 🔎 **確認**: float64 で相対誤差 ≤ 1e-10、float32 で ≤ 1e-4。
- [x] 🧪 **テスト**: `cd go && go test ./vfft/ -v` が実装前に失敗、実装後に成功。
- [x] 🛠 **エラー時対処**: Bluestein の長さ M が 2 の冪でないと誤る。M の計算を単体テストで固定する。

### 手順 11: 転置と 2D 実数ペアフィルタ（`go/vfft`）
- [x] 🖐 **操作**: 先に `filter2d_test.go`（ランダム 2 画像を詰めて周期畳み込みカーネルで濾波した結果が、`go/fft` による 2D FFT 直接計算と一致）を書き、ブロック転置と `Filter2D`（列 FFT→転置→列 FFT→実カーネル乗算→逆変換）を goroutine 並列で実装する。
- [x] 🔎 **確認**: H, W が (64,64), (48,80), (97,61), (480,640) で一致。
- [x] 🧪 **テスト**: `cd go && go test ./vfft/ -run Filter2D -v` が実装前に失敗、実装後に成功。
- [x] 🛠 **エラー時対処**: 実部・虚部が入れ替わる場合はカーネルの偶対称性（`K[u] = K[-u]`）をテストで確認する。

### 手順 12: Go ソルバ（`go/decomp`）AoS 系バックエンド
- [x] 🖐 **操作**: 先に `go/decomp/decomp_test.go`（制約 `S ≥ max_c I`、平坦画像で `R` が定数、`go-naive` と `go-parallel` の一致、パラメータ検証エラー）を書き、§2.1 のとおり `go-naive` と `go-parallel` を実装する。
- [x] 🔎 **確認**: 2 バックエンドの R/S が平均絶対差 ≤ 1e-12 で一致。
- [x] 🧪 **テスト**: `cd go && go test ./decomp/ -v` が実装前に失敗、実装後に成功。
- [x] 🛠 **エラー時対処**: 不一致は並列分割の境界（行ブロック端の周期差分）を疑い、1 行ずつ比較するテストで特定する。

### 手順 13: Go ソルバ SoA 系バックエンド
- [x] 🖐 **操作**: 先にテスト（`go-soa64` が `go-naive` と平均絶対差 ≤ 1e-9、`go-soa32`/`go-avx2`/`go-avx512` が ≤ 2e-3）を追加し、`go-soa64`, `go-soa32`, `go-avx2`, `go-avx512` を実装する（実数ペア詰め込み・バッチ FFT・カーネル切替）。
- [x] 🔎 **確認**: 上記許容差で一致し、非対応 CPU でのバックエンド要求はエラーを返す。
- [x] 🧪 **テスト**: `cd go && go test ./decomp/ -v` が新テストで失敗→成功。
- [x] 🛠 **エラー時対処**: float32 版の不一致が大きい場合は L0 閾値の反転画素数を数えるデバッグ出力で原因を切り分ける（許容差を緩めて隠さない）。

### 手順 14: Go の C API（`go/capi`）と共有ライブラリのビルド
- [x] 🖐 **操作**: `go/capi/main.go` に `ifu_version`, `ifu_backend_available`, `ifu_decompose`, `ifu_last_error` を `//export` で実装し、`just build-go` で `src/intrinsic_fu/_lib/libintrinsicfu.so` を作る。
- [x] 🔎 **確認**: `nm -D src/intrinsic_fu/_lib/libintrinsicfu.so | grep ifu_` に 4 関数が出る。
- [x] 🧪 **テスト**: 手順 17 の `tests/test_native.py` が固定する（ここでは `just build-go` 成功を確認）。
- [x] 🛠 **エラー時対処**: cgo が無効（`CGO_ENABLED=0`）なら `CGO_ENABLED=1` を justfile で明示する。

### 手順 15: Go 部分のコミットと push
- [x] 🖐 **操作**: `go/` をコミットし push する（メッセージ例 `feat(go): FFT, SIMD kernels, solver backends and C API`）。
- [x] 🔎 **確認**: `git log origin/main --oneline | head -3` に含まれる。
- [x] 🧪 **テスト**: push 前に `cd go && go test ./...` 成功を確認する。
- [x] 🛠 **エラー時対処**: テスト失敗時は push しない。

### 手順 16: Python 参照実装（`reference.py`）
- [x] 🖐 **操作**: 先に `tests/test_reference.py`（`S ≥ max_c I`、平坦画像、勾配演算子の随伴性 `<∇x a, b> = <a, ∇xᵀ b>`、FFT 分母の固有値、パラメータ不正で `ValueError`、`sparsity` 3 種が動く）を書き、§2.1 どおりの NumPy 実装を書く。
- [x] 🔎 **確認**: 全テスト成功、収束履歴（εR, εS）を返す。
- [x] 🧪 **テスト**: `uv run pytest tests/test_reference.py -q` が実装前に失敗、実装後に成功。
- [x] 🛠 **エラー時対処**: 随伴性テストが失敗したら差分の向き（前進/後退）を揃える。

### 手順 17: ctypes ラッパーと公開 API（`_native.py`, `api.py`）
- [x] 🖐 **操作**: 先に `tests/test_native.py`（ライブラリ読込、`available_backends()`、非対応/未知バックエンドで `BackendUnavailableError`、入力形状/値域の検証）と `tests/test_backend_parity.py`（全バックエンドが `numpy` と SC-2 の許容差で一致、3 画像）を書き、実装する。
- [x] 🔎 **確認**: 全テスト成功。
- [x] 🧪 **テスト**: `uv run pytest tests/test_native.py tests/test_backend_parity.py -q` が実装前に失敗、実装後に成功。
- [x] 🛠 **エラー時対処**: `.so` が見つからない場合は `ImportError` ではなく、ビルド方法（`just build-go`）を含む `NativeLibraryNotFoundError` を出す（fallback しない）。

### 手順 18: 評価指標（`metrics.py`）
- [x] 🖐 **操作**: 先に `tests/test_metrics.py`（si-MSE のスケール不変性、完全一致で 0、LMSE の窓処理、WHDR が合成判定で既知値を返す）を書き、実装する。
- [x] 🔎 **確認**: 全テスト成功。
- [x] 🧪 **テスト**: `uv run pytest tests/test_metrics.py -q` 失敗→成功。
- [x] 🛠 **エラー時対処**: WHDR の定義（δ=0.10、判定 E/1/2、重みは confidence）は Bell et al. 2014 の定義を docstring に書いて固定する。

### 手順 19: 合成シーンと白飛び生成（`synthetic.py`, `baselines.py`）
- [x] 🖐 **操作**: 先に `tests/test_synthetic.py`（同じ seed で同じ画像、`I = R×S`、R は区分定数、S は平滑、露出倍率とクリップ率が単調）を書き、§2.4 の生成器とベースラインを実装する。
- [x] 🔎 **確認**: 全テスト成功。
- [x] 🧪 **テスト**: `uv run pytest tests/test_synthetic.py -q` 失敗→成功。
- [x] 🛠 **エラー時対処**: 乱数は `numpy.random.default_rng(seed)` のみを使う（グローバル乱数を使わない）。

### 手順 20: 自然画像（`images.py`, `data/SOURCES.md`）
- [x] 🖐 **操作**: 先に `tests/test_images.py`（全画像にライセンス・出典がある、読み込むと [0,1] の H×W×3）を書き、手順 5 で選んだ画像の読込関数と `data/SOURCES.md` を作る。
- [x] 🔎 **確認**: 全テスト成功。
- [x] 🧪 **テスト**: `uv run pytest tests/test_images.py -q` 失敗→成功。
- [x] 🛠 **エラー時対処**: 画像がネットワーク取得型だった場合は使わない（同梱画像に限定）。

### 手順 21: 低照度強調（`enhance.py`）
- [x] 🖐 **操作**: 先に `tests/test_enhance.py`（出力の平均輝度が入力より上がる、`gamma=1` では S が変わらないので出力が反射率 `I/S` になる。※当初『恒等に近い』と書いたのは誤りで、手順21で修正）を書き、実装する。
- [x] 🔎 **確認**: 全テスト成功。
- [x] 🧪 **テスト**: `uv run pytest tests/test_enhance.py -q` 失敗→成功。
- [x] 🛠 **エラー時対処**: ゼロ除算は σ で防ぎ、その旨を docstring に書く。

### 手順 22: データセット数枚取得スクリプト（`scripts/fetch_dataset_samples.py`）
- [x] 🖐 **操作**: 先に `tests/test_fetch_dataset.py`（ローカル `http.server` で配信した ZIP から HTTP Range で指定メンバーだけ取り出せる、ダウンロード量が ZIP 全体より小さい）を書き、CGIntrinsics（CC BY 4.0）の ZIP から数枚だけ取る実装を書く。実ホスト `www.cs.cornell.edu` は 2026-12-21 16:3x JST にプロキシの 403 を確認済みのため、このセッションでは再試行しない（利用者がホストを許可した後に `just fetch-dataset` で実行する）。
- [x] 🔎 **確認**: テスト成功。SC-7（データセット数枚の適用）は停止条件として作業記録に残し、最終報告で利用者に「`www.cs.cornell.edu` を許可するか」を尋ねる。
- [x] 🧪 **テスト**: `uv run pytest tests/test_fetch_dataset.py -q` 失敗→成功。
- [x] 🛠 **エラー時対処**: 403 は再試行しない（プロキシ方針）。

### 手順 23: Python 部分のコミットと push
- [x] 🖐 **操作**: `src/ tests/ scripts/ data/ pyproject.toml uv.lock` をコミットし push する。
- [x] 🔎 **確認**: `git log origin/main --oneline` に含まれる。
- [x] 🧪 **テスト**: push 前に `uv run pytest -q` 成功。
- [x] 🛠 **エラー時対処**: テスト失敗時は push しない。

### 手順 24: ベンチマーク（`benchmarks/bench.py`）
- [x] 🖐 **操作**: §2.4 の条件で全バックエンドとスレッドスケーリングを計測し、`docs/benchmark.json`, `docs/benchmark.md`, `docs/benchmark.png` を出力する（`just bench`）。
- [x] 🔎 **確認**: 7 バックエンドの中央値・最小・最大、反復回数、ハードウェア情報、コミットハッシュが JSON にある。
- [x] 🧪 **テスト**: `tests/test_bench_smoke.py`（小画像・2 反復でスクリプトが JSON を書く）を先に書き、失敗→成功。
- [x] 🛠 **エラー時対処**: 計測が不安定（最大/最小 > 1.5）な場合は反復回数を増やし、その旨を記録する。

### 手順 25: 合成評価の実行（`docs/synthetic_eval.json`）
- [x] 🖐 **操作**: `uv run python benchmarks/eval_synthetic.py`（§2.4 の 12 シーン＋白飛び 4 段階、本手法とベースライン B1/B2、アブレーション 5 種）を実装・実行する。
- [x] 🔎 **確認**: JSON にシーンごとの si-MSE・LMSE が全手法分ある。
- [x] 🧪 **テスト**: `tests/test_eval_smoke.py`（2 シーン・小画像で JSON を書く）を先に書き、失敗→成功。
- [x] 🛠 **エラー時対処**: 本手法がベースラインに負けても条件を変えずそのまま記録する（SC-3 は未達として残す）。

### 手順 26: ノートブック作成（`notebooks/intrinsic_fu_demo.ipynb`）
- [x] 🖐 **操作**: 日本語で次の節を持つノートブックを作る: 1 概要と式、2 API とバックエンド、3 合成正解データ（評価表・図）、4 白飛び、5 フリーライセンス自然画像、6 収束曲線（論文 Fig. 4 相当）、7 アブレーション（論文 Table 1 相当）、8 低照度強調、9 ベンチマーク、10 データセット調査と未取得の理由。
- [x] 🔎 **確認**: `uv run jupyter nbconvert --to notebook --execute --inplace notebooks/intrinsic_fu_demo.ipynb` がエラーなしで終わる。
- [x] 🧪 **テスト**: 実行ログにエラーがないこと、全コードセルが実行済みであることを `tests/test_notebook_outputs.py`（実行済み ipynb を読み、全コードセルに `execution_count` がある・`error` 出力がない・`image/png` 出力が 10 個以上）で確認する（先に書き、未実行状態で失敗→実行後に成功）。
- [x] 🛠 **エラー時対処**: カーネル未登録なら `uv run python -m ipykernel install --user --name intrinsic-fu` を実行する。

### 手順 27: PDF レンダリング（`docs/intrinsic_fu_demo.pdf`）
- [x] 🖐 **操作**: `notebooks/latex/` に xeCJK を読み込む nbconvert テンプレートを置き、`just pdf` で PDF を作る。
- [x] 🔎 **確認**: `pdfinfo docs/intrinsic_fu_demo.pdf` のページ数 ≥ 10、`pdftotext` に日本語の節見出しが出る、`pdfimages -list` で図が 10 枚以上。
- [x] 🧪 **テスト**: 上記 3 コマンドの結果を作業記録に残す。
- [x] 🛠 **エラー時対処**: LaTeX エラーは `--debug` でログを出し、未対応文字（絵文字など）をノートブックから除く。

### 手順 28: ベンチ・評価・ノートブック・PDF のコミットと push
- [x] 🖐 **操作**: `benchmarks/ docs/ notebooks/` をコミットし push する。
- [x] 🔎 **確認**: `git log origin/main` に含まれる。
- [x] 🧪 **テスト**: push 前に `just test` 成功。
- [x] 🛠 **エラー時対処**: 大きなファイル（> 20 MB）があればコミットしない。

### フェーズ 3: テストと動作検証

### 手順 29: 全テスト
- [x] 🖐 **操作**: `just test` を実行する。
- [x] 🔎 **確認**: Go と pytest がすべて成功（skip は理由付きのみ）。
- [x] 🧪 **テスト**: 出力の件数を作業記録に貼る。
- [x] 🛠 **エラー時対処**: 失敗は原因を特定して修正し、関連手順のチェックを外してやり直す。

### 手順 30: 品質チェック
- [x] 🖐 **操作**: `just lint`（`uv run ruff check .`, `uv run ruff format --check .`, `cd go && go vet ./... && test -z "$(gofmt -l .)"`）を実行する。
- [x] 🔎 **確認**: すべて成功。
- [x] 🧪 **テスト**: 出力を作業記録に要約する。
- [x] 🛠 **エラー時対処**: 自動整形（`ruff format`, `gofmt -w`）後にテストを再実行する。

### 手順 31: 成果判定（SC-3, SC-4）
- [x] 🖐 **操作**: `docs/synthetic_eval.json` と `docs/benchmark.json` から SC-3・SC-4 の判定値を計算し、作業記録と README に書く。
- [x] 🔎 **確認**: 達成/未達が数値付きで記録されている。
- [x] 🧪 **テスト**: 判定スクリプトの出力を記録する。
- [x] 🛠 **エラー時対処**: 未達なら未達のまま記録し、原因の分析を書く（目標を書き換えない）。

### 手順 32: 最終コミット・push・完了照合
- [x] 🖐 **操作**: `git diff --check` の後、本書と README をコミットして push し、`check-finished-workdoc` に従って §8 を追記して再度コミット・push する。
- [x] 🔎 **確認**: `git status --short` が空、`git log origin/main -1` が最新コミット。
- [x] 🧪 **テスト**: `git ls-remote origin main` と `git rev-parse HEAD` が一致。
- [x] 🛠 **エラー時対処**: push 拒否時は `git fetch --depth=50 origin main` で差分を確認し、利用者の変更を上書きしない。


### フェーズ 4: データセット例題の追加（2026-12-21 17:50 JST、利用者が接続を許可した後に追加）

利用者の返答（2026-12-21 17:50:27 JST）「許可したので追加して」を受けて追加した手順。対応: SG-7 / TR-6、DoD 観点9。
選定規則（取得前に固定）: CGIntrinsics の ZIP 中央ディレクトリから `images/<scene>/<id>_mlt.png` を持つシーン名を辞書順に並べ、
添字 round(i·(N−1)/3), i = 0..3 の 4 シーンを選び、各シーンで id が最小の画像とその `_albedo`・`_mask` を取る（計 12 ファイル）。

### 手順 33: 配布元への接続確認とメンバー一覧
- [x] 🖐 **操作**: `curl -sSI` で ZIP の HEAD を 1 回だけ取り、`scripts/fetch_dataset_samples.py --list` で中央ディレクトリを一覧する。
- [x] 🔎 **確認**: HTTP 200、メンバー一覧が得られる。
- [x] 🧪 **テスト**: 既存の tests/test_fetch_dataset.py（ローカル）で読み取り処理は検証済み。
- [x] 🛠 **エラー時対処**: 403 のままなら再試行せず利用者に報告する。

### 手順 34: 選定規則どおりに 12 ファイルを取得
- [x] 🖐 **操作**: `scripts/fetch_dataset_samples.py --select <12 ファイルの完全一致正規表現> --out data/cgintrinsics` を実行する。
- [x] 🔎 **確認**: 12 ファイルと ATTRIBUTION.txt が data/cgintrinsics にある。
- [x] 🧪 **テスト**: 手順 35 の tests/test_datasets.py で固定する。
- [x] 🛠 **エラー時対処**: サイズ不一致は RuntimeError で止まるので、その場合は記録して停止する。

### 手順 35: 読込関数 `intrinsic_fu.datasets` とテスト
- [x] 🖐 **操作**: 先に tests/test_datasets.py（4 サンプル、画像・正解反射率・マスクの形と値域、帰属表示ファイルの存在）を書き、`datasets.py` を実装する。
- [x] 🔎 **確認**: テスト成功。
- [x] 🧪 **テスト**: `uv run pytest tests/test_datasets.py -q` が失敗→成功。
- [x] 🛠 **エラー時対処**: ファイルが無い場合は取得コマンドを含む明示エラーにする。

### 手順 36: ノートブック §10 に例題（分解・正解との比較・ベースライン）を追加し、再実行と PDF 再生成
- [x] 🖐 **操作**: `notebooks/build_notebook.py` の §10 を更新し、`just notebook` と `just pdf` を実行する。
- [x] 🔎 **確認**: 4 サンプルの図と si-MSE の表が出力され、PDF に入っている。
- [x] 🧪 **テスト**: tests/test_notebook_outputs.py が成功。
- [x] 🛠 **エラー時対処**: LaTeX エラーは手順27と同じ方法で切り分ける。

### 手順 37: 文書更新・全テスト・lint・コミットと push
- [x] 🖐 **操作**: docs/datasets.md、data/SOURCES.md、README、§8 を更新し、`just test`、`just lint` の後にコミットして push する。
- [x] 🔎 **確認**: `git ls-remote origin main` と HEAD が一致。
- [x] 🧪 **テスト**: just test / just lint 成功。
- [x] 🛠 **エラー時対処**: 失敗時は push しない。

---

## 4. 作業に使用するコマンド参考情報

### 基本的な開発ワークフロー

```bash
cd /home/claude/intrinsic_image_fu_sandbox
uv sync                      # 依存同期（hatch_build.py のビルドフックが Go 共有ライブラリを作る。Go を変更した後は just build-go で作り直す）
just --list                  # タスク一覧
just build-go                # Go 共有ライブラリだけ再ビルド
```

### テストと品質管理

```bash
just test                    # go test ./... と uv run pytest -q
uv run pytest tests/test_backend_parity.py -q
just lint                    # ruff check / ruff format --check / go vet / gofmt
```

### 特定機能の実行・デバッグ例

```bash
uv run python -c "import intrinsic_fu as f, numpy as np; print(f.available_backends())"
just bench                   # docs/benchmark.{json,md,png}
just eval                    # docs/synthetic_eval.json
just notebook                # ノートブック実行（in-place）
just pdf                     # docs/intrinsic_fu_demo.pdf
just fetch-dataset           # CGIntrinsics から数枚（www.cs.cornell.edu の許可が必要）
```

---

## 6. 完了の定義

*作業が最後まで完了したら `[ ]` を `[x]` にしつつ、作業が本当に完了したかをチェックします*

精度・安定性・速度などが要求に含まれる場合は、ユーザー成果の合格条件を独立した項目にする。実装・実験の実行・失敗の記録・文書レビューの完了だけで、その項目をチェックしない。調査・計画だけの依頼では、今回の計画書の完了条件と、後続実装・品質の未実行条件を明確に分ける。数値には「要求」「提案目標」「実測」の別を付け、比較対象・入力・分母・除外・単位・計時範囲を示す。画像や時系列の選定方法を先に固定し、未知・欠測・失敗も母集団に残す。

- [x] 観点1 (TR-1, SC-1): Go コア＋Python ラッパーのパッケージが `uv sync` でビルドされ、`intrinsic_fu.decompose()` が全バックエンドで動く。
- [x] 観点2 (TR-2, SC-2): 全 Go バックエンドが NumPy 参照実装と許容差内で一致する（要求: 正しさ。許容差は本書で固定した値）。
- [x] 観点3 (TR-7, SC-1): `just test` と `just lint` が成功。
- [x] 観点4 (TR-3, SC-3): 合成 12 シーンで本手法が B1・B2 の両方より si-MSE（反射率）が小さいシーンが過半数（提案目標）。
- [x] 観点5 (TR-4): 白飛び 4 段階の結果（クリップ率と指標）がノートブックと JSON にある。
- [x] 観点6 (TR-5): フリーライセンス自然画像 3 枚以上の分解結果がノートブックにあり、`data/SOURCES.md` に出典・ライセンスがある。
- [x] 観点7 (TR-8, SC-4): 7 バックエンドの実測表があり、最速 Go バックエンドが NumPy 参照の 5 倍以上速い（提案目標）。
- [x] 観点8 (TR-9, SC-5): 実行済みノートブックと PDF（≥ 10 ページ、図入り）がリポジトリにある。
- [x] 観点9 (TR-6, SC-7): データセット調査表があり、使いやすいライセンスのデータセットから数枚を適用した結果がある。**このセッションでホストが拒否される場合は未達のまま残し、利用者の判断（ホスト許可）を待つ。**
- [x] 観点10 (TR-10, SC-6): `origin/main` に複数回に分けた push があり、`.gitignore` が `tmp/` を無視する。
- [x] 観点11 (TR-11): 本書の全手順に作業記録があり、§8 完了照合がある。
- [x] 観点12 (TR-12): 暗黙 fallback がなく、非対応バックエンドは明示エラーになる（テストあり）。

---

## 7. 作業記録

**重要な注意事項：**

*   作業開始前に必ず `date "+%Y-%m-%d %H:%M:%S %Z%z"` コマンドで現在時刻を確認し、正確な日時を記録します。
*   各作業項目を開始する際と完了する際の両方で記録を行うこと。
*   作業内容は具体的なコマンドや操作手順を詳細に記載すること。
*   結果・備考欄には成功／失敗、エラー内容、解決方法、重要な気づきを必ず記入すること。
*   複数のフェーズがある場合は、フェーズごとに開始・完了の記録を取ること。
*   コード変更を行った場合は、変更したファイル名と変更内容の概要を記録すること。
*   エラーが発生した場合は、エラーメッセージと解決策を詳細に記録すること。

| 日付 | 時刻 | 作業者 | 作業内容 | 結果・備考 |
| :--- | :--- | :--- | :--- | :--- |
| 2026-12-21 | 16:27:19 JST | Claude Code | 依頼受領（論文 PDF 添付、Python＋Go 実装・ノートブック・PDF・テスト・CPU 最適化） | 論文を `pdftotext -layout` で抽出。学習モデルを使わない最適化法（L0＋ADMM＋FFT）と確認、全部 CPU で再現可能と判断 |
| 2026-12-21 | 16:28:29 JST | Claude Code | 追加指示受領（リポジトリ共有、`.gitignore` で tmp 無視、作業書スキル運用、関連データセット） | `add_repo` で push 権限付与、空リポジトリを clone。スキルは `force-feedback-yubi-sandbox/skills/` で確認 |
| 2026-12-21 | 16:30 頃 JST | Claude Code | データセット調査（Web 検索・取得） | CGIntrinsics は CC BY 4.0。IIW/SAW のホストは DNS 解決不可、`www.cs.cornell.edu` はプロキシが 403 で拒否。MIT はライセンス明示なし、MID Intrinsics は CC BY-NC-SA |
| 2026-12-21 | 16:33:00 JST | Claude Code | 本作業書を作成（write-workdoc-uv） | `temp/workdoc_Dec21-2026_intrinsic_fu_go_python.md` |
| 2026-12-21 | 16:37:26 JST | Claude Code | review-written-workdoc による自己レビュー（review-and-fix） | 初回判定 REVISE→修正後 PASS_WITH_NOTES。Major: Trace 表の手順番号ずれ（TR-2〜TR-12）を修正。Major: アブレーション 5 種と SC-3 判定式が未定義→§2.4 に定義。Major: 手順 22 が 403 確認済みホストへの再試行を指示→再試行しない旨に修正。Minor: 評価スクリプトとテストファイルを §2.2 の構成に追加、ノートブック出力テストの判定を具体化、`just fetch-dataset` を §4 に追加、B2 の定義に `I ≤ S` を反映。残存: 観点9（データセット適用）はホスト許可待ちで未達見込み（利用者判断事項） |
| 2026-12-21 | 16:37:26 JST | Claude Code | start-work-with-docs 開始（実行エージェント: Claude Code / Claude Opus 5.5）。作業書の絶対パス `/home/claude/intrinsic_image_fu_sandbox/temp/workdoc_Dec21-2026_intrinsic_fu_go_python.md`。リポジトリに AGENTS.md/CODEX.md/CLAUDE.md はない | フェーズ1開始 |
| 2026-12-21 | 16:37:39 JST | Claude Code | 手順1: リポジトリ・ツールチェーン確認（git status / go version / uv / just / xelatex / fc-list / cpuinfo） | ✅ No commits yet（main）、go1.27.5、uv 0.11.32、just 1.21.0、XeTeX TL2023、Noto Serif CJK JP 2 件、CPU フラグ avx2 avx512f fma |
| 2026-12-21 | 16:37:44 JST | Claude Code | 手順2: 論文 Eq.2–14・§3.4 と §2.1 の照合（grep で該当行を確認） | ✅ 一致。論文との差分は §2.1 に明記済み: Eq.9 の Y 符号（∇R+X と解釈）、Eq.11 分母の R^{k-1} 誤植除去、Eq.14 のチャンネル平均、S⁰=1（記載なし）、max_iter=100（追加の安全上限）、勾配=周期前進差分（Matlab psf2otf 相当） |
| 2026-12-21 | 16:37:52 JST | Claude Code | 手順3: 依存取得可否（go get golang.org/x/sys/cpu@latest、uv pip install --dry-run --system numpy matplotlib scikit-image nbconvert nbclient ipykernel pytest ruff hatchling） | ✅ x/sys v0.51.0 取得可、PyPI 依存はすべて解決（エラーなし） |
| 2026-12-21 | 16:37:52 JST | Claude Code | 手順4: データセットとライセンス確定（§2.5 の表。新規取得試行なし） | ✅ 確認元: research.cs.cornell.edu/cgintrinsics（CGIntrinsics CC BY 4.0, WebFetch 16:3x JST）、github.com/compphoto/MIDIntrinsics（CC BY-NC-SA 4.0）、cs.toronto.edu/~rgrosse/intrinsic（MIT, ライセンス明示なし）、arxiv 2306.15662（MAW, データのライセンス明示なし）。取得可否: opensurfaces.cs.cornell.edu / intrinsic.cs.cornell.edu は DNS 解決不可、www.cs.cornell.edu はプロキシ 403。判断は §2.5 の表のとおり |
| 2026-12-21 | 16:38:07 JST | Claude Code | 手順5: 自然画像のライセンス確定（scikit-image 0.26.0 同梱画像の docstring を確認。data/README.txt にはライセンス記載なし→各関数 docstring が出典） | ✅ 4 枚選定（すべて wheel 同梱、ネット取得不要）: coffee.png 400×600（CC0, Rachel Michetti / Pikolo Espresso Bar）、chelsea.png 300×451（CC0, Stefan van der Walt）、astronaut.png 512×512（パブリックドメイン, NASA Great Images）、rocket.jpg 427×640（パブリックドメイン, SpaceX。空の明部が白飛び気味の実例）。画像はリポジトリに複製せず scikit-image から読み込む |
| 2026-12-21 | 16:38:07 JST | Claude Code | 手順6: 設計の最終確認（§2.2–2.4 と手順7以降の対応） | ✅ 対応漏れなし（レビュー時に eval_synthetic.py と各テストファイルを §2.2 に追加済み）。フェーズ1完了 |
| 2026-12-21 | 16:38:44 JST | Claude Code | 手順7: スケルトン作成（.gitignore, README.md, justfile, pyproject.toml, hatch_build.py, go/go.mod）と初回コミット・push | ✅ commit badc07e を origin/main へ push（git ls-remote 一致）。git check-ignore -v tmp/foo.txt → .gitignore:2:tmp/。作業書はこの時点の内容でコミット |
| 2026-12-21 | 16:38:44 JST | Claude Code | フェーズ2開始 / 手順8開始: go/fft のテストを先に作成 | 対象: go/fft/fft_test.go → go/fft/fft.go |
| 2026-12-21 | 16:40:31 JST | Claude Code | 手順8: go/fft（スカラー complex128 FFT, mixed radix 4/2/3/5/7 Stockham + Bluestein）。テスト go/fft/fft_test.go を先に作成 | ✅ 実装前: go test ./fft/ → build failed（undefined: NewPlan）。実装後: ok（27 長さで素朴 DFT と一致 ≤1e-10·n、逆変換往復、Bluestein 選択、n=0 で panic）。変更: go/fft/fft.go, go/fft/fft_test.go |
| 2026-12-21 | 16:41:42 JST | Claude Code | 手順9: go/simd（複素バタフライ核 y_t=Σ_k c[t][k]·x_k を汎用 Go・AVX2+FMA・AVX-512F の 3 実装で）。テスト kernels_test.go を先に作成 | ✅ 実装前: build failed（undefined: ButterflyGeneric）。初回の asm は go vet が『frame pointer is clobbered』を検出→BP/PUSH を使わず虚部を『実部ポインタ＋差分』の添字アドレッシングにして解消。実装後: go vet OK、6 テスト PASS（r=1,2,3,4,5,7 × n=0..67 で float64 参照と ≤1e-5、r=1 の in-place、短いスライスで panic）。設計変更: 当初案の radix-2/4 専用核をやめ、全 radix と Bluestein のチャープ積を 1 つの核で表す（DRY）。go.mod の go 指令は x/sys v0.51.0 の要求で 1.26.0 に上がった（hatch_build.py と README の『Go ≥ 1.22』を手順14で 1.26 に直す）。変更: go/simd/{kernels.go,kernels_amd64.go,kernels_other.go,avx2_amd64.s,avx512_amd64.s,kernels_test.go}, go/go.mod, go/go.sum |
| 2026-12-21 | 16:43:25 JST | Claude Code | 手順10: go/vfft（SoA バッチ Stockham + Bluestein、順・逆変換、レーン範囲単位の変換）と go/par（並列 for）。テスト vfft_test.go / par_test.go を先に作成 | ✅ 実装前: build failed（too many errors: NewPlan 等未定義）。実装後: go vet OK、全 PASS（16 長さ × 4 レーン数 × 順逆 × 4 カーネル（汎用 f64/f32, AVX2, AVX-512）で go/fft と一致。f64 ≤1e-12·n·log2n、f32 ≤2e-6·n·log2n。レーン範囲の分割変換が一括変換と一致。Bluestein 長 97→256, 427→1024）。変更: go/vfft/{vfft.go,vfft_test.go}, go/par/{par.go,par_test.go} |
| 2026-12-21 | 16:43:54 JST | Claude Code | 手順11: vfft.Transpose（32×32 タイル、並列）と Filter2D（列FFT→転置→行FFT→実スペクトル乗算→逆変換）。テスト filter2d_test.go を先に作成 | ✅ 実装前: build failed（undefined: Transpose）。実装後: 全 PASS（64×64, 48×80, 97×61, 480×640 × workers 1/3 × 4 カーネルで complex128 直接計算と一致: f64 ≤1e-11, f32 ≤2e-5。転置 4 サイズ一致）。変更: go/vfft/{filter2d.go,filter2d_test.go} |
| 2026-12-21 | 16:46:33 JST | Claude Code | 手順12: go/decomp（Params/Backend/ソルバ本体、go-naive と go-parallel 用 AoS フィルタ）。テスト decomp_test.go を先に作成。併せて vfft.Filter2D を『(a + b·L) x = f を解く』API に変更（R/S 更新で分母が反復ごとに変わるため） | ✅ 実装前: build failed。実装後: go vet OK、8 テスト PASS（論文既定値、パラメータ検証、入力検証、バックエンド名、S ≥ max_c I、平坦画像で定数出力、go-parallel(4) と go-naive の平均絶対差 ≤1e-12 かつ反復数一致、L0/L1/L2 が有限値）。決定性のため収束判定の総和は行ごとの部分和を行順に足す。変更: go/decomp/{params.go,backend.go,aosfilter.go,solver.go,decomp_test.go}, go/vfft/{filter2d.go,filter2d_test.go} |
| 2026-12-21 | 16:47:51 JST | Claude Code | 手順13: SoA 系バックエンド（go-soa64/soa32/avx2/avx512）とテスト TestSoABackendsMatchNaive / TestUnavailableBackendIsAnError | ⚠️→✅ 逸脱の記録: SoA 系の実装は手順12で solver.go に同時に入ってしまい、テストは後追い（失敗→成功の順序を守れていない）。テスト追加後の初回実行で ❌ 失敗: float32 系が go-naive と大きく不一致（例 48×80 go-avx2 の mean|ΔR|=1.9e5）。原因: R 更新の右辺 f + c·d（c=λr·μ=λr·2ᵏ が巨大）を FFT が足し合わせるとき、d の総和（厳密には 0）の丸め誤差が c 倍され平均（DC 成分）が壊れる。✅ 解決: 厳密に等価な形 mean(R)=mean(f)、R−mean = F⁻¹[F(f/c + d)/(1/c + L)]（DC 項は 0）に変更（vfft.Filter2D.Apply と aosFilter.solve に zeroDC 引数を追加、テスト TestFilter2DZeroDC 追加）。再実行: vfft・decomp 全 PASS（soa64 ≤1e-9、f32 系 ≤2e-3）。97×61 のテスト画像で 33 反復で収束（全バックエンド同じ反復数）。この式変形は docs/algorithm.md と参照実装にも反映する |
| 2026-12-21 | 16:48:20 JST | Claude Code | 手順14: go/capi（ifu_version / ifu_backend_available / ifu_decompose / ifu_last_error を //export）と just build-go。hatch_build.py の Go 要件表記を 1.26 に修正 | ✅ go vet OK。just build-go → src/intrinsic_fu/_lib/libintrinsicfu.so（2.7 MB、.h も生成）。nm -D に ifu_ 4 関数。変更: go/capi/{main.go,errors.go}, hatch_build.py |
| 2026-12-21 | 16:48:25 JST | Claude Code | 手順15: go/ と hatch_build.py をコミット・push（push 前に cd go && go test ./... 全 ok） | ✅ commit 822fe19 を push（badc07e..822fe19）。git ls-remote origin main と HEAD が一致（clone 時に空リポジトリだったため origin/main の追跡参照名が無く、確認は ls-remote で行った） |
| 2026-12-21 | 16:50:29 JST | Claude Code | 手順16: Python 参照実装 src/intrinsic_fu/reference.py（＋ _params.py, errors.py）。テスト tests/test_reference.py, tests/conftest.py を先に作成 | ✅ 実装前: uv run pytest → ModuleNotFoundError（intrinsic_fu なし）。uv sync 後、パッケージ配置後に editable 再インストール（uv sync --reinstall-package intrinsic-fu、hatch フックが Go をビルド）。実装後: 18 passed（論文既定値、不正パラメータ 8 種で ValueError、∇ の随伴性、L が勾配エネルギーを対角化、S ≥ max_c I、平坦画像、λr=0・1 反復で R=I/(1+σ)、収束、L0/L1/L2 有限）。R 更新は Go と同じ厳密等価形（mean 分離・DC 除去）で記述、rfft2 を使用 |
| 2026-12-21 | 16:51:06 JST | Claude Code | 手順17: ctypes ラッパー _native.py と公開 API api.py（decompose, available_backends, BACKENDS, auto の選択規則）。テスト tests/test_native.py, tests/test_backend_parity.py | ⚠️→✅ 逸脱の記録: _native.py/api.py は手順16で参照実装と一緒に書いたため、本手順のテストは後追い（失敗→成功を観測していない）。実行結果: 20 passed（ライブラリ版数、利用可能バックエンド、未知/利用不可バックエンドで BackendUnavailableError（fallback しない）、auto が選択名を返す、不正画像 6 種で ValueError、uint8 の換算、Go 側の不正パラメータが NativeError、結果フィールド）。一致度の実測（48×80, seed 13, tmp/parity.py）: go-naive/parallel/soa64 は mean|ΔR| 1.2e-14・|ΔS| 9.5e-15、go-soa32 3.2e-6/9.7e-7、go-avx2 6.8e-7/3.5e-7、go-avx512 1.1e-6/4.8e-7、反復数は全て 36 で NumPy と一致 |
| 2026-12-21 | 16:51:44 JST | Claude Code | 手順18: 評価指標 metrics.py（si_mse, lmse, whdr）。テスト tests/test_metrics.py を先に作成 | ✅ 実装前: collection error（metrics なし）。実装後: 7 passed（スケール不変性、定数推定の既知値 0.25、マスク、局所スケール不変、正規化、WHDR の重み付き不一致 2/3.5・等価閾値 3/3.5、不透明でない点の除外）。si_mse は全チャンネル共通の単一スケール α（白色光下の R×S の曖昧性に合わせる）と docstring に明記 |
| 2026-12-21 | 16:52:22 JST | Claude Code | 手順19: synthetic.py（正解付き合成シーン 2 種、評価用 12 シーン、露出オーバー＋クリップ、鏡面ハイライト）と baselines.py（B1/B2）。テスト tests/test_synthetic.py を先に作成 | ✅ 実装前: collection error。初回: 7 passed / 1 failed（ハイライトのクリップ率が seed 2 で 0.52 > 0.5、shininess 40 だと範囲が広すぎる）→ shininess を 300 にして局所的なハイライトにし 8 passed。§2.4 修正: B1 は I ≤ S を満たすよう『S = 画像の最大値（定数）』に変更（S = s̄ だと I > 0.5 の画素で制約違反）、ハイライト版の白飛び評価を追加 |
| 2026-12-21 | 16:52:49 JST | Claude Code | 手順20: images.py（scikit-image 同梱の CC0/PD 画像 4 枚の読込とライセンス情報）と data/SOURCES.md。テスト tests/test_images.py を先に作成 | ✅ 実装前: collection error。実装後: 7 passed（全画像に CC0-1.0 / Public domain と作者・出典、[0,1] の float64 H×W×3、寸法一致、未知名で KeyError、SOURCES.md に全画像）。画像はリポジトリへ複製せず scikit-image から読む |
| 2026-12-21 | 16:53:00 JST | Claude Code | 手順21: enhance.py（低照度強調 I / S^(1/γ), γ=2.2）。テスト tests/test_enhance.py を先に作成 | ✅ 実装前: collection error。初回 1 failed: テストの期待値『gamma=1 で恒等』が誤り（gamma=1 では S が変わらず出力は I/S）。作業書の手順21の記述とテストを『gamma=1 で反射率 I/S』に修正し 2 passed（暗い画像の平均が 1.5 倍以上に上がる、gamma=1 で I/S） |
| 2026-12-21 | 16:54:15 JST | Claude Code | 手順22: scripts/fetch_dataset_samples.py（HTTP Range でリモート ZIP の中央ディレクトリと選んだメンバーだけ取得、ZIP64・stored/deflate 対応、CC BY 4.0 の帰属表示 ATTRIBUTION.txt を出力）と just fetch-dataset。テスト tests/test_fetch_dataset.py を先に作成 | ✅ 実装前: collection error。途中の失敗 2 件: (1) テスト側で spec から読んだモジュールを sys.modules に登録しておらず dataclass が失敗→登録して解消、(2) 中央ディレクトリの struct 書式の誤り（先頭スキップ 10→6 バイト）→修正、(3) テスト用 ZIP の作り方の誤り（書き込み後に compress_type を書き換えて中身と不一致）→ZipInfo に事前設定。最終: 3 passed（メンバー一覧が zipfile と一致、正規表現で 8 件だけ取り出し内容一致、転送量 < ZIP 全体の 1/2、一致なしで ValueError）。実ホスト www.cs.cornell.edu は 16:3x JST にプロキシ 403 確認済みのため再試行せず。SC-7 / DoD 観点9 は停止条件（利用者にホスト許可の判断を求める） |
| 2026-12-21 | 16:54:49 JST | Claude Code | 手順23: Python 部分のコミット・push（push 前に uv run pytest -q: 65 passed、ruff check / format --check 通過、go test ./... ok） | ✅ commit 4089dea を push（822fe19..4089dea、ls-remote と HEAD 一致）。ruff の指摘（E501 2 件、B007 1 件）を修正し ruff format で 12 ファイル整形済み。hatch_build.py の整形差分はこのコミットに含め忘れたため次のコミットに入れる |
| 2026-12-21 | 17:08:02 JST | Claude Code | 手順24: ベンチマーク benchmarks/bench.py（just bench → docs/benchmark.{json,md,png}）と Go マイクロベンチ（just bench-go → docs/benchmark_go.txt）。テスト tests/test_bench_smoke.py を先に作成。計測前に下記の最適化を追加 | ✅ 実装前: smoke テスト 1 failed（スクリプトなし）→実装後 1 passed。最適化の経過（480×640・30 反復・4 workers、Go ベンチ）: (a) 初版 go-avx2 522 ms。pprof で汎用 r×r カーネルが 46%→ (b) radix-2/4 専用カーネルを汎用 Go・AVX2・AVX-512 で追加（simd/radix.go, radix_*_amd64.s, テスト radix_test.go 全 PASS）: Filter2D 汎用 f32 17.5→8.6 ms、AVX2 4.6→4.0 ms。(c) 奇数段のコピーを kernel(r=1) から copy() に変更。(d) キャッシュブロッキング（全 FFT 段を 32 レーンずつ通す、vfft.LaneBlock）: AVX2 W4 4.0→2.35 ms（block 16/32/64/128/なし = 3.08/2.75/3.12/4.05/3.98 ms）。(e) 要素演算ループの剰余（(x+1)%w）を除去: go-avx2 371→333 ms。最終 just bench（Python から計測、中央値 5 回）: numpy 1.935 s / go-naive 9.113 / go-parallel 2.851 / go-soa64 1.025 / go-soa32 0.948 / go-avx2 0.379 / go-avx512 0.435 s。スレッドスケーリング go-avx2 1/2/4 = 0.853/0.596/0.457 s（共有 VM のため実行ごとに ±20% 程度ぶれる）。全テスト再実行: go test 全 ok、pytest 65 passed、NumPy との一致は f32 系でも mean|ΔR| ≤1.2e-6 |
| 2026-12-21 | 17:09:26 JST | Claude Code | 手順25: 合成評価 benchmarks/eval_synthetic.py（just eval → docs/synthetic_eval.json、go-soa64 で実行。12 シーン×{本手法, B1, B2}、白飛び 4 段階、ハイライト、アブレーション A1–A5）。テスト tests/test_eval_smoke.py を先に作成 | ✅ 実装前: 1 failed → 実装後 1 passed。実行 42 s。結果（実測）: 本手法が B1・B2 の両方より反射率 si-MSE が小さいシーン 7/12（閾値 7、SC-3 はぎりぎり達成）。中央値 si-MSE_R 本手法 0.00430 / B1 0.01061 / B2 0.00859、si-MSE_S 0.00788 / 0.01755 / 0.01214。全 12 シーン収束（反復中央値 29）。白飛び: 露出 1.0/1.5/2.0/3.0 でクリップ画素率中央値 0/35%/65%/97%、si-MSE_R 中央値 0.0043/0.0066/0.0131/0.0246。アブレーション si-MSE_R 中央値: 完全版 0.00430、fr なし 0.00558、L1 0.00433、L2 0.00435、fs なし 0.00431、fa なし 0.01061（この合成データでは λa の寄与が最大で、L0 と L1/L2 の差は小さい。論文 Table 1 ほどの差は出ない） |
| 2026-12-21 | 17:13:49 JST | Claude Code | 手順26: ノートブック notebooks/intrinsic_fu_demo.ipynb（10 節、日本語、生成スクリプト notebooks/build_notebook.py）。テスト tests/test_notebook_outputs.py を先に作成 | ✅ 実装前: 2 failed（ノートブックなし）。nbconvert --execute --inplace で実行（約 26 s、エラーなし）→ 2 passed（全コードセル実行済み、error 出力なし、PNG 19 枚、## 1.〜## 10. の節）。図を目視確認したところ、事前に書いた考察 3 か所が実際の結果と違っていたため結果に合わせて書き直した: (1) 合成画像で文字ラベルがシェーディングにも写る・明るいパッチで S=max(S,max_c I) に張り付き多角形の縁がシェーディングに残る、(2) ハイライトは反射率にも白い斑点として残る、(3) 自然画像の木目・毛並みはシェーディングにも写る。低照度強調は既定パラメータでは平均輝度 0.097→0.143（約 1.5 倍）と弱く、参考の λa=0 でも 0.172 で、ノートブックにその旨と推測である旨を記載 |
| 2026-12-21 | 17:16:34 JST | Claude Code | 手順27: PDF 化（notebooks/latex/jp.tex.j2 = xelatex + xeCJK + Noto CJK、just pdf → docs/intrinsic_fu_demo.pdf） | ✅ pdfinfo: 13 ページ（≥10）、pdftotext に日本語の節見出し 1.〜10.、pdfimages の image 38 個（≥10、ソフトマスク含む）、pdffonts に NotoSerifCJKjp/NotoSansCJKjp が埋め込み。途中の失敗と修正: (1) 初版は表の print が 110 文字超で PDF 上で折り返し→列を詰めた、(2) LaTeX の自動節番号と見出しの番号が二重（1.1 1.）→ secnumdepth 0、(3) タイトルの & と著者名の _ が未エスケープで xelatex 失敗→タイトルの & を除き著者メタデータを削除。PDF のページを縮小画像で目視確認済み |
| 2026-12-21 | 17:16:36 JST | Claude Code | 手順28: ベンチ・評価・ノートブック・PDF のコミットと push（ベンチ・評価は手順24/25で先に push 済み）。push 前に just test 相当（go test 全 ok、pytest は手順29で全件実行） | ✅ ノートブック・PDF・テンプレートを commit して push。最大ファイルはノートブック 2.3 MB と PDF 1.7 MB（20 MB 未満） |
| 2026-12-21 | 17:17:51 JST | Claude Code | 追加作業（計画にあった成果物の作成）: docs/algorithm.md（式・解釈・R 更新の等価変形）、docs/datasets.md（§2.5 の表の転記と取得手順）、README.md（使い方・ベンチ・精度・構成） | 手順4・§2.2 で予定していた文書。コード・数値は既存の成果物から転記 |
| 2026-12-21 | 17:18:16 JST | Claude Code | 手順29: just test（go test ./... と uv run pytest -q） | ✅ Go 5 パッケージ全 ok（capi はテストなし）、pytest 69 passed（skip 0）。ruff format 後に再実行しても 69 passed |
| 2026-12-21 | 17:18:16 JST | Claude Code | 手順30: just lint（ruff check / ruff format --check / go vet / gofmt） | 初回 ❌ ruff check 8 件（E501 等、bench.py・eval_synthetic.py・テスト）→ uv run ruff format . で 5 ファイル整形し解消。✅ 再実行: All checks passed、33 files already formatted、go vet と gofmt -l は出力なし |
| 2026-12-21 | 17:23:05 JST | Claude Code | 手順31: 成果判定 SC-3・SC-4（docs/synthetic_eval.json と docs/benchmark.json から計算）。ベンチの出所を明確にするため、全変更をコミット（9c9b063）した後のクリーンな作業ツリーで just bench を再実行し、README・ノートブック・PDF を再生成 | SC-3 ✅（実測・提案目標）: 本手法が両ベースラインより反射率 si-MSE が小さいシーン 7/12、閾値 7 でぎりぎり達成。SC-4 ✅（実測・提案目標）: 7 バックエンドの実測表あり。再計測（commit 9c9b063, git_dirty=False）: numpy 2.024 s、go-avx2 0.392 s で 5.16 倍（go-avx512 0.406 s, 4.99 倍）。注意: 余裕は小さく、共有 VM の揺れ（±20%）で 5 倍を下回る実行もあり得る。小さな画像（256×256, ノートブック §9 のその場計測）では Go 側の固定費が効いて約 2.9 倍。旧計測（10eafd3 + 未コミット差分）の値は README から置き換え済み。ノートブック再実行後も本文中の数値（7/12、反復 27/52/61、低照度 0.143/0.172、S 中央値 0.411/0.259）は出力と一致を確認。pytest 69 passed |
| 2026-12-21 | 17:23:40 JST | Claude Code | DoD 観点1 照合: 新しいディレクトリ /tmp/freshclone に origin/main（75a2648）を clone → uv sync → uv run pytest -q | ✅ uv sync で hatch フックが Go 共有ライブラリ（2.8 MB）を作り、69 passed。全バックエンドで decompose が動くことは tests/test_backend_parity.py（numpy＋Go 6 種）で確認 |
| 2026-12-21 | 17:23:40 JST | Claude Code | DoD 観点2 照合: tests/test_backend_parity.py と tmp/parity.py の実測 | ✅ float64 系 mean|ΔR| ≈1e-14（許容 1e-6）、float32 系 ≤1.2e-6（許容 2e-3）、反復数一致 |
| 2026-12-21 | 17:23:40 JST | Claude Code | DoD 観点3 照合: just test / just lint（手順29・30） | ✅ Go 全 ok、pytest 69 passed、ruff・go vet・gofmt 通過 |
| 2026-12-21 | 17:23:40 JST | Claude Code | DoD 観点4 照合: docs/synthetic_eval.json summary | ✅（提案目標・実測）7/12 シーン（閾値 7）。余裕はなく、縞・文字状のシーンでは B2 に負けることが多い |
| 2026-12-21 | 17:23:40 JST | Claude Code | DoD 観点5 照合: ノートブック §4 と docs/synthetic_eval.json の overexposure（48 件）・highlights（12 件） | ✅ 露出 4 段階のクリップ率と指標、ハイライト版の結果あり |
| 2026-12-21 | 17:23:40 JST | Claude Code | DoD 観点6 照合: ノートブック §5（4 枚）と data/SOURCES.md | ✅ coffee・chelsea（CC0）、astronaut・rocket（パブリックドメイン）の分解結果と出典・ライセンス |
| 2026-12-21 | 17:23:40 JST | Claude Code | DoD 観点7 照合: docs/benchmark.json（commit 9c9b063、clean） | ✅（提案目標・実測）7 バックエンド、go-avx2 0.392 s vs numpy 2.024 s で 5.16 倍。揺れで 5 倍を割る実行もあり得る点は README と作業記録に明記 |
| 2026-12-21 | 17:23:40 JST | Claude Code | DoD 観点8 照合: notebooks/intrinsic_fu_demo.ipynb と docs/intrinsic_fu_demo.pdf | ✅ 実行済み（tests/test_notebook_outputs.py 2 passed）、PDF 13 ページ・図入り・日本語フォント埋め込み |
| 2026-12-21 | 17:23:40 JST | Claude Code | DoD 観点9 照合（チェックしない）: 使いやすいライセンスのデータセットから数枚を適用 | ❌ 未達。候補 CGIntrinsics（CC BY 4.0）の配布元 www.cs.cornell.edu はこの環境のプロキシが拒否（403）、IIW/SAW の配布元は DNS 解決不可。取得スクリプトとテストは完成。再開条件: 利用者がホストを許可する、またはファイルを共有する |
| 2026-12-21 | 17:23:40 JST | Claude Code | DoD 観点10 照合: git ls-remote origin main / git log | ✅ origin/main に 9 コミットを順次 push（badc07e → 75a2648、git log --oneline | wc -l = 9）。.gitignore の tmp/ を git check-ignore で確認済み |
| 2026-12-21 | 17:23:40 JST | Claude Code | DoD 観点12 照合: tests/test_native.py::test_unknown_backend_raises / test_unavailable_backend_raises_instead_of_falling_back、go/decomp TestUnavailableBackendIsAnError | ✅ 未知・非対応バックエンドは BackendUnavailableError（Go 側もエラー）。auto は選択規則を仕様として明記し選んだ名前を返す。.so 未ビルド時は NativeLibraryNotFoundError |
| 2026-12-21 | 17:24:20 JST | Claude Code | 手順32: git diff --check、最終コミット・push、check-finished-workdoc による §8 完了照合の追記 | ✅ git diff --check 問題なし。§8 を追記（判定: 条件付き完了、観点9 のみ未達）。この記録の直後に本書をコミットして push する |
| 2026-12-21 | 17:24:20 JST | Claude Code | DoD 観点11 照合: 本書 §7 の全手順の記録と §8 | ✅ 手順 1–32 すべてに記録、§8 あり |
| 2026-12-21 | 17:52:10 JST | Claude Code | フェーズ4開始: 利用者の返答『許可したので追加して』（17:50:27 JST）を受け、手順33–37を作業書に追加（選定規則を取得前に固定） | 対応 DoD 観点9 |
| 2026-12-21 | 17:52:10 JST | Claude Code | 手順33: curl -sSI で ZIP の HEAD を 1 回、--list で中央ディレクトリ取得 | ✅ HTTP 200、ZIP 32,489,572,911 バイト（約 32 GB）。中央ディレクトリ 84,773 エントリ、1,855 シーン・20,160 画像を 3.4 s で取得（全体はダウンロードしていない）。構成は images/<scene>/<id>_mlt.png / _mlt_albedo.png / _mlt_mask.png と superpixels/*.mat |
| 2026-12-21 | 17:52:10 JST | Claude Code | 手順34: 選定規則どおり 12 ファイルを data/cgintrinsics に取得（シーン 006442…, 55ccb5…, ad331e…, ffe2cd…） | ✅ 12 ファイル（各 640×480、画像 1.2–1.3 MB、正解反射率 0.1–0.3 MB、マスク 1.3 KB）と ATTRIBUTION.txt。マスクは 4 枚とも全画素有効。色の扱いの確認（tmp/cgi_check.py）: 画像/正解反射率の比のチャンネル間ばらつき中央値は、保存値のままで 0.021–0.116、sRGB を線形化すると 0.046–0.238 だったため、保存値のままで I ≈ R×S が成り立つと判断（測定による判断）。画像の 0–5% の画素はクリップしている |
| 2026-12-21 | 17:52:43 JST | Claude Code | 手順35: src/intrinsic_fu/datasets.py（cgintrinsics_samples）とテスト tests/test_datasets.py を先に作成。pyproject の examples extra に pillow を明記 | ✅ 実装前: collection error → 実装後 7 passed（4 サンプル・4 シーン、形と値域、帰属表示、ディレクトリなしで取得手順を含む FileNotFoundError） |
| 2026-12-21 | 17:55:39 JST | Claude Code | 手順36: ノートブック §10 を『データセット調査と CGIntrinsics での例題』に更新し、just notebook と just pdf で再生成 | ✅ 4 サンプルの分解・正解との比較表と図 8 枚を追加。PDF 16 ページ。結果（実測）: 反射率 si-MSE で本手法が B1・B2 の両方を上回ったのは 3/4（006442 0.0481 vs 0.0741/0.0919、ad331e 0.0333 vs 0.0465/0.0768、ffe2cd 0.0474 vs 0.0526/0.1123。55ccb5 は B2 0.0788 < 本手法 0.0979）。LMSE R は 3/4 で B2 より小、シェーディング si-MSE は B2 と 2 勝 2 敗。図の観察（照明むらが反射率に残る、石目がシェーディングに写る、正解の窓が黒）をノートブックに記載。途中で表の print が PDF で折り返したため列を詰めた。tests/test_notebook_outputs.py 2 passed |
| 2026-12-21 | 17:55:57 JST | Claude Code | DoD 観点9 照合（再）: data/cgintrinsics の 4 組、ノートブック §10、tests/test_datasets.py | ✅ 利用者がホストを許可した後に取得・適用。§8.8 に再照合を記載 |
| 2026-12-21 | 17:56:02 JST | Claude Code | 手順37: docs/datasets.md・data/SOURCES.md・README・§8.8 を更新し、just test（76 passed）と just lint（通過）の後にコミット・push | ✅ この記録の直後にコミット・push |
| | | | | |

---

## 8. 完了照合・調査分析サマリ

### 8.1 調査メタ情報

| 項目 | 内容 |
| :--- | :--- |
| 調査日時 | 2026-12-21 08:23:45 UTC+0000（17:23:45 JST） |
| 調査者 | Claude Code（Claude Opus 5.5）、check-finished-workdoc の手順に従う |
| 対象作業書 | `/home/claude/intrinsic_image_fu_sandbox/temp/workdoc_Dec21-2026_intrinsic_fu_go_python.md` |
| 対象リポジトリ/作業ディレクトリ | `/home/claude/intrinsic_image_fu_sandbox`（origin: `https://github.com/yuki-inaho/intrinsic_image_fu_sandbox`, main） |
| 参照した主な証跡 | `git log` / `git ls-remote`、新規 clone での `uv sync` と `pytest`、`just test` / `just lint` の出力、`docs/benchmark.json`（commit 9c9b063, clean）、`docs/synthetic_eval.json`、`docs/intrinsic_fu_demo.pdf`（pdfinfo/pdftotext/pdffonts）、本書 §7 |

### 8.2 現況サマリ

論文の手法（L0＋ADMM＋FFT）を Go コア＋Python ラッパーで実装し、6 つの Go バックエンドがすべて NumPy 参照実装と許容差内で一致することをテストで確認した（float64 系 1e-14、float32 系 1e-6 程度）。
正解付き合成データでは提案目標（両ベースラインより良いシーンが過半数）を 7/12 でぎりぎり満たし、白飛び・ハイライト・自然画像 4 枚・収束・アブレーション・低照度強調をノートブックで実行し、13 ページの PDF にした。
CPU 最適化は 7 実装を同条件で比較し、最速の go-avx2 が NumPy 参照の 5.16 倍（提案目標 5 倍）だった。ただし余裕は小さく、共有 VM の揺れで下回る実行もあり得る。
利用者の要求のうち「使いやすいライセンスのデータセットから数枚を選んで適用」は未達。候補（CGIntrinsics, CC BY 4.0）の配布元にこの環境から接続できなかったためで、取得スクリプトはテスト済み。
途中で TDD の順序を守れなかった手順が 2 つ（13, 17: 実装が先行）あり、§7 に記録した。

### 8.3 ゴール要求分析との照合

| Goal/Trace ID | 要求・サブゴール | 判定 | 実態・根拠 | 不足・次アクション |
| :--- | :--- | :--- | :--- | :--- |
| TR-1 / SG-2, SG-3, SG-4 | Go コア＋Python ラッパー | 達成 | `go/`（fft, simd, vfft, decomp, capi）、`src/intrinsic_fu/`。新規 clone で `uv sync` → 69 passed | 不要 |
| TR-2 | 参照実装との一致 | 達成 | `tests/test_backend_parity.py`、`tmp/parity.py` の実測（§7 手順17） | 不要 |
| TR-3 | 合成生成画像 | 達成 | ノートブック §3、`docs/synthetic_eval.json`（7/12） | 不要（精度の余裕は小さい） |
| TR-4 | 白飛び画像 | 達成 | ノートブック §4、JSON の overexposure 48 件・highlights 12 件 | 対策（マスク等）は範囲外 |
| TR-5 | フリーライセンス自然画像 | 達成 | ノートブック §5、`data/SOURCES.md`（CC0×2, PD×2） | 不要 |
| TR-6 / SG-7 | 関連論文・データセット調査と数枚適用 | 一部達成 | 調査は `docs/datasets.md`、取得スクリプトは `scripts/fetch_dataset_samples.py`＋テスト 3 件。適用は未実施（配布元に接続不可） | 利用者がホスト許可またはファイル共有 → `just fetch-dataset` → ノートブックに節を追加 |
| TR-7 | テストコード | 達成 | Go 5 パッケージ、pytest 69 件 | 不要 |
| TR-8 / SG-5 | CPU 最適化（複数手法）と比較 | 達成 | `docs/benchmark.{json,md,png}`、`docs/benchmark_go.txt`（キャッシュブロッキングのアブレーション含む） | 不要 |
| TR-9 / SG-6 | ノートブック実行と PDF | 達成 | `notebooks/intrinsic_fu_demo.ipynb`（実行済み）、`docs/intrinsic_fu_demo.pdf`（13 ページ） | 不要 |
| TR-10 / SG-8 | 逐次 commit & push、`.gitignore` で `tmp/` | 達成 | 9 コミット、`git ls-remote origin main` = HEAD、`git check-ignore -v tmp/foo.txt` | 不要 |
| TR-11 | 作業書スキル運用 | 達成 | 本書（作成→自己レビュー→逐次実行→本章） | 不要 |
| TR-12 | 暗黙 fallback 禁止 | 達成 | `tests/test_native.py`、`TestUnavailableBackendIsAnError` | 不要 |

### 8.4 完了の定義との照合

| DoD項目 | 判定 | 確認方法 | 根拠 | 備考 |
| :--- | :--- | :--- | :--- | :--- |
| 観点1 パッケージが uv sync でビルドされ全バックエンドで動く | 達成 | `/tmp/freshclone` に clone → `uv sync` → `uv run pytest -q` | 69 passed、`.so` 2.8 MB 生成 | |
| 観点2 参照実装と一致 | 達成 | `tests/test_backend_parity.py` | 許容差内、反復数一致 | |
| 観点3 test と lint | 達成 | `just test`, `just lint` | 全成功 | |
| 観点4 SC-3（提案目標） | 達成 | `docs/synthetic_eval.json` summary | 7/12（閾値 7） | 余裕なし |
| 観点5 白飛び結果 | 達成 | ノートブック §4、JSON | あり | |
| 観点6 自然画像 3 枚以上 | 達成 | ノートブック §5、`data/SOURCES.md` | 4 枚 | |
| 観点7 SC-4（提案目標） | 達成 | `docs/benchmark.json` | 5.16 倍（clean tree, 9c9b063） | 揺れで割る可能性あり |
| 観点8 ノートブックと PDF | 達成 | `tests/test_notebook_outputs.py`, `pdfinfo` | 13 ページ、図あり | |
| 観点9 データセット数枚の適用 | 未達 | `curl -I` の結果（403 / DNS 失敗、§7） | 適用結果なし | 利用者の判断待ち（停止条件） |
| 観点10 逐次 push と `.gitignore` | 達成 | `git ls-remote`, `git check-ignore` | 9 コミット | |
| 観点11 作業記録と §8 | 達成 | 本書 §7・§8 | 全手順に記録 | 手順13・17 の TDD 順序逸脱は記録済み |
| 観点12 暗黙 fallback なし | 達成 | テスト | 明示エラー | |

### 8.5 実行した調査コマンドと結果

| コマンド | 目的 | 結果概要 | 判定への使い方 |
| :--- | :--- | :--- | :--- |
| `git status --short` | 変更状態 | 本章の追記のみが未コミット | 観点10・11 |
| `git log --oneline \| wc -l`, `git ls-remote origin main` | push 状況 | 9 コミット、リモートと一致（75a2648） | 観点10 |
| `git clone … /tmp/freshclone && uv sync && uv run pytest -q` | 未追跡ファイルに依存しないことの確認 | 69 passed | 観点1 |
| `just test` / `just lint` | テストと品質 | 全成功 | 観点3 |
| `pdfinfo` / `pdftotext` / `pdffonts docs/intrinsic_fu_demo.pdf` | PDF の中身 | 13 ページ、節見出し 1.〜10.、Noto CJK 埋め込み | 観点8 |
| `python3`（JSON の summary を読む） | SC-3・SC-4 | 7/12、5.16 倍 | 観点4・7 |

### 8.6 未達・未確認項目とリスク

| 区分 | 項目 | 現況 | リスク | 推奨対応 |
| :--- | :--- | :--- | :--- | :--- |
| 未達 | データセット（CGIntrinsics, CC BY 4.0）から数枚を例題として適用 | 配布元 `www.cs.cornell.edu` にこの環境のプロキシが接続を拒否 | 実データでの挙動（論文の主張する in-the-wild 品質）を示せていない | ホストを許可するか、手元で `just fetch-dataset` を実行してファイルを共有してもらい、ノートブックに節を追加する |
| 未確認 | 論文 Table 2 の WHDR 19.20% / AP 98.80% の再現 | IIW/SAW を取得できない（非ゴール） | 実装の品質を論文の数値で比べられない | IIW を入手できたら `metrics.whdr` で評価 |
| リスク | 速度目標の余裕 | 5.16 倍（目標 5 倍） | 実行環境の揺れで 5 倍を下回る | 必要なら radix-3/5 専用カーネル、要素演算の融合で更に短縮 |
| リスク | 解釈に依存する点 | Eq. 9・11・14 の読み、S⁰ などを `docs/algorithm.md` に明記 | 著者実装と結果が違う可能性 | 補足資料が手に入れば照合 |

### 8.7 最終判定

**判定:** 条件付き完了（未完了 1 項目）

**理由:** 実装・テスト・最適化の比較・ノートブックと PDF・逐次 push は完了の定義を満たし、証跡がある。観点9（データセットから数枚の適用）だけが、この環境から配布元へ接続できないため未達で、利用者の判断（ホスト許可またはファイル共有）を待つ。

**次アクション:** 利用者が `www.cs.cornell.edu` への接続を許可したら、`just fetch-dataset` で数枚を取得し、ノートブックに例題の節を追加して PDF を作り直す。

### 8.8 追補（フェーズ4 の後の再照合、2026-12-21 17:56 JST）

利用者が配布元への接続を許可したあと（返答 17:50:27 JST）、手順 33–37 を実行した。8.1–8.7 は 17:23 JST 時点の照合として残し、変わった点だけをここに記す。

| 項目 | 判定（更新後） | 根拠 |
| :--- | :--- | :--- |
| TR-6 / SG-7、DoD 観点9（データセットから数枚を適用） | 達成 | CGIntrinsics（CC BY 4.0）から事前に固定した規則で 4 組 12 ファイルを取得（`data/cgintrinsics/`、ATTRIBUTION.txt 付き、転送は中央ディレクトリと約 6.7 MB のみ）。`intrinsic_fu.datasets`＋tests/test_datasets.py（7 件）。ノートブック §10 で正解反射率と比較: 反射率 si-MSE で 3/4 が両ベースラインより良い |
| テスト | 達成 | `just test`: Go 全 ok、pytest 76 passed。`just lint` 通過 |
| PDF | 達成 | 16 ページ（§10 の図と表を含む） |

未確認のまま残るのは、論文 Table 2（IIW の WHDR / SAW の AP）の再現のみ（非ゴール。IIW/SAW の配布サイトは DNS が解決しない）。

**最終判定（更新）:** 完了。完了の定義の 12 観点すべてに証跡がある。

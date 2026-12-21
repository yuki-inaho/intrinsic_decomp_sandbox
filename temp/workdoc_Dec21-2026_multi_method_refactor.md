# 作業計画書 兼 記録書: 複数手法化のための再設計（SOLID/KISS/DRY）、STAR・JieP の追加、リポジトリとモジュールの改名

---

**日付：** `2026年12月21日`（JST, 作成開始 2026-12-21 19:17:16 JST+0900）
**作業ディレクトリ・リポジトリ:** `/home/claude/intrinsic_image_fu_sandbox`（Git リポジトリ、ブランチ `main`、開始時点の HEAD `fecfc53` = `origin/main`。リモート `https://github.com/yuki-inaho/intrinsic_image_fu_sandbox`。手順 25 で GitHub 上の名前を変える）
**作業者：** `Claude Code (Claude Opus 5.5)`。コミットの著者は作業環境の実効値 `Claude <noreply@anthropic.com>`、末尾に `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>` を付ける。
**前作業:** `temp/workdoc_Dec21-2026_intrinsic_fu_go_python.md`（Fu et al. ICME 2019 の Go コア＋Python 実装。37 手順・DoD 12 観点すべて完了）。本書はその上に積む第 2 期の作業書であり、前作業の成果物（7 バックエンド、ノートブック、PDF、テスト 76 件）を壊さないことを前提とする。
**入力資料:**
- 利用者の依頼文（2026-12-21 19:12 JST、コーディネーター経由）: 「これについても同時に SOLID/KISS/DRY 再利用性・拡張性があり、いい感じの形に実装して。追加で 2 手法くらいでよい。で、リポジトリ名やモジュール名も適した感じに書き換えといて。」と、利用者が別所から貼り付けた調査メモ（低照度画像の明るさ補正で模様・輪郭を保ちつつシェーディングを平準化する目的で、JieP・STAR・STGV-AIC が有力という内容。メモ内のリンクと数値は検証前の資料として扱う）。
- STAR 論文: Jun Xu et al., "STAR: A Structure and Texture Aware Retinex Model", IEEE TIP 2020（arXiv 1906.06690。WebFetch で式を取得済み）。
- JieP 論文: Bolun Cai et al., "A Joint Intrinsic-Extrinsic Prior Model for Retinex", ICCV 2017（CVF Open Access。WebFetch で式を取得済み。ただし形状事前の重み式は抽出で崩れていた）。
**使用スキル（利用者指定、前作業と同じ運用）:** `write-workdoc-uv` → `review-written-workdoc` → `start-work-with-docs`（DoD まで逐次実行）→ 完了照合（§8）。

---

## 1. 作業目的

本日の作業（第 2 期）は、以下の目標を達成するために実施します。

*   **目標1（再設計）:** 1 論文専用だったパッケージを、**手法を差し替え・追加できる構成**に作り直す。共通の「手法」インターフェースとレジストリを Go と Python の両側に置き、画像の検証・バックエンド解決・ネイティブ呼び出し・結果の型を 1 か所にまとめる（SOLID の単一責任・開放閉鎖・依存性逆転、KISS、DRY）。
*   **目標2（手法追加）:** 低照度画像を明るくしながら物体本来の色・模様・輪郭を保ち、シェーディングの明暗差を平準化する目的に合う非ニューラル手法を **2 つ**追加する。貼り付けメモで最有力とされた **STAR（TIP 2020）** と **JieP（ICCV 2017）** を論文の式から実装する（NumPy 参照＋Go）。
*   **目標3（改名）:** リポジトリ名・Python パッケージ名・Go モジュール名・共有ライブラリ名・C API 接頭辞を、複数手法を含む内容に合う名前に変える。
*   **目標4（検証と記録）:** テスト、低照度の比較評価、手法別の実行時間、ノートブックと PDF を更新し、前回と同じく逐次コミット＆プッシュする。

### 1.1 ゴール要求分析

*   **ユーザーの直観的・直截的な目的:** 「Fu 手法だけの実装を、手法を足しやすいきれいな形にして、低照度補正に向いた手法を 2 つ足し、名前もそれに合わせたい。どの手法がどんな画像で効くか、速さはどうかも確かめたい。」
*   **明示要求:**
    - ER-1: SOLID/KISS/DRY、再利用性・拡張性のある形に実装し直す。
    - ER-2: 手法を 2 つ程度追加する。
    - ER-3: リポジトリ名とモジュール名を適した名前に書き換える。
    - ER-4（前回依頼の継続）: Go コア＋Python ラッパー、テスト、ノートブックと PDF、CPU 実行時間の最適化と比較、逐次コミット＆プッシュ、作業書スキル運用。
*   **暗黙の制約:**
    - IC-1: 既存の Fu 実装の結果と速度を変えない（リファクタで数値が変わったら回帰）。
    - IC-2: 追加手法は非ニューラル（貼り付けメモと前回の方針どおり）。公式コードを移植する場合はライセンスを記録する。ライセンスが確認できないコードは複製せず、論文の式から実装する。
    - IC-3: 暗黙の fallback を作らない（未知の手法名・バックエンド名は明示エラー）。
    - IC-4: 貼り付けメモの数値やリンクは検証前の資料。採否は論文本文と自前の測定で決める。
    - IC-5: GitHub リポジトリの改名は利用者の依頼に含まれる。新しい名前と URL を報告する。
*   **サブゴール:** SG-1 再設計、SG-2 共通数値部品（勾配・重み付きラプラシアン・PCG）、SG-3 STAR、SG-4 JieP、SG-5 低照度強調の共通化と評価、SG-6 改名、SG-7 文書・ノートブック・PDF、SG-8 テスト・lint・プッシュ。
*   **成功基準（数値には区別を付ける）:**
    - SC-1（要求）: `intrinsic_decomp.decompose(image, method=..., backend=...)` が 3 手法すべてで動く。未知の手法・バックエンドは例外。
    - SC-2（提案目標、手順 4 で固定）: Fu の 7 バックエンドの NumPy 一致度が前回値から悪化しない（f64 系 mean|ΔR| ≤ 1e-12、f32 系 ≤ 5e-6）。go-avx2 の 640×480・30 反復の時間が前回 0.392 s の ±20% 以内。
    - SC-3（提案目標）: STAR・JieP の Go 実装が NumPy 参照と mean|ΔR|, mean|ΔS| ≤ 1e-6 で一致する。
    - SC-4（提案目標、手順 4 で固定）: 低照度の合成縞テスト（照明比 8 倍・模様比 2 倍）で、STAR と JieP の強調結果が「照明比 ≤ 3.0」かつ「暗部の縞コントラスト ≥ 1.6」。対照（大域ガンマ I^(1/2.2)）は縞コントラストが 2^(1/2.2) ≈ 1.37 に落ちるので、この基準で対照と区別できる。
    - SC-5（提案目標）: 640×480 で STAR・JieP の Go（4 ワーカー）が NumPy 参照の 3 倍以上速い。
    - SC-6（要求）: 新しい名前の GitHub リポジトリの `main` に、本作業のコミットが複数回に分けて push されている。
    - SC-7（要求）: 実行済みノートブックと PDF に 3 手法の比較（分解、低照度強調、速度）がある。
    - SC-8（要求）: 手法の追加手順が文書化され、追加に要る変更が「Go の手法パッケージ 1 つ＋登録 1 行」「Python の手法モジュール 1 つ＋登録 1 行」に収まっている（STAR・JieP の追加差分で確認）。
*   **非ゴール:** STGV-AIC・RRM・LR3M などの 3 手法目以降の実装、CBM3D などのノイズ除去、PIE リポジトリ作例画像の取得（ライセンス未確認のため使わない）、論文表の NIQE/VIF の再現、AVX アセンブリを新手法に書くこと（新手法の最適化は goroutine 並列化と配列配置に限る。理由は §2.1）。

### 1.2 サブゴール構造

| サブゴール | 内容 | 対応フェーズ・手順 | 対応 DoD |
| :--- | :--- | :--- | :--- |
| SG-1 | 手法インターフェース・レジストリ・共通結果型・共通検証 | フェーズ 2 手順 8–11 | 観点1, 観点9 |
| SG-2 | 共通数値部品（Neumann 勾配、3×3 平均・最大、重み付きラプラシアン、PCG） | 手順 11 | 観点3 |
| SG-3 | STAR | 手順 13–14 | 観点3, 観点4 |
| SG-4 | JieP | 手順 15–16 | 観点3, 観点4 |
| SG-5 | 低照度強調の共通化と評価 | 手順 17–18 | 観点5 |
| SG-6 | 改名（パッケージ・モジュール・ライブラリ・リポジトリ） | 手順 6–7, 25–26 | 観点7 |
| SG-7 | 文書・ノートブック・PDF | 手順 21–23 | 観点8 |
| SG-8 | テスト・lint・速度・push | 手順 12, 19–20, 24, 27–29 | 観点2, 観点6, 観点10, 観点11 |

### 1.3 トレーサビリティ方針

| ID | 要求または制約 | 対応 | 証拠 |
| :--- | :--- | :--- | :--- |
| TR-1 | ER-1 再設計 | 手順 5, 8–11, 21 | `docs/architecture.md`、Go `method` パッケージ、Python `core.py`/`registry.py`、作業記録 |
| TR-2 | ER-2 手法 2 つ | 手順 2–3, 13–16 | `go/methods/star2020`, `go/methods/jiep2017`, `src/intrinsic_decomp/methods/`、テスト |
| TR-3 | ER-3 改名 | 手順 6–7, 25–26 | `git mv` の差分、GitHub API の応答、新 URL |
| TR-4 | IC-1 Fu の回帰なし | 手順 1, 10, 19, 27 | 一致度と時間の前後比較（作業記録） |
| TR-5 | IC-2 ライセンス | 手順 2, 21 | `docs/algorithm.md` の出典節、`README.md` |
| TR-6 | SC-4 低照度 | 手順 4, 17–18, 28 | `docs/lowlight_eval.json` |
| TR-7 | SC-5 速度 | 手順 19, 28 | `docs/benchmark_methods.{json,md}` |
| TR-8 | SC-7 ノートブック・PDF | 手順 22–23 | `notebooks/intrinsic_decomp_demo.ipynb`, `docs/intrinsic_decomp_demo.pdf` |
| TR-9 | IC-3 fallback なし | 手順 10, 27 | `tests/test_api.py` の例外テスト |
| TR-10 | ER-4 逐次 push | 手順 12, 20, 24, 26, 29 | `git log origin/main` |

---

## 2. 作業内容

### 2.1 設計方針（調査結果に基づく。実装はこの節に従う）

**名前（ER-3）:** 内容は「画像 I を反射率 R とシェーディング（照明）S に分ける変分法の内在画像分解・Retinex 分解」なので、次に揃える。

| 対象 | 旧 | 新 |
| :--- | :--- | :--- |
| GitHub リポジトリ | `yuki-inaho/intrinsic_image_fu_sandbox` | `yuki-inaho/intrinsic_decomp_sandbox`（利用者の既存の命名 `*_sandbox` に合わせる） |
| ローカル作業ディレクトリ | `/home/claude/intrinsic_image_fu_sandbox` | 手順 25 の後も同じパスを使う（ローカルのパス名は成果物ではない） |
| Python 配布名 / import 名 | `intrinsic-fu` / `intrinsic_fu` | `intrinsic-decomp` / `intrinsic_decomp` |
| Go モジュール | `github.com/yuki-inaho/intrinsic_image_fu_sandbox/go` | `github.com/yuki-inaho/intrinsic_decomp_sandbox/go` |
| Go の Fu ソルバパッケージ | `go/decomp` | `go/methods/fu2019` |
| 共有ライブラリ | `libintrinsicfu.so` | `libintrinsicdecomp.so` |
| C API 接頭辞 | `ifu_` | `idc_` |
| ノートブック / PDF | `intrinsic_fu_demo.*` | `intrinsic_decomp_demo.*` |
| 手法名 | — | `fu2019`, `star2020`, `jiep2017` |

**構成（ER-1, SOLID/KISS/DRY）:**

```
go/
  fft/ simd/ vfft/ par/        （変更なし。Fu の FFT 系の最適化部品）
  imgops/                      （新規・共有）Neumann 前進差分とその随伴、3×3 箱平均・最大、
                               重み付きラプラシアン作用素、並列 PCG、RGB→V（HSV の明度）
  method/                      （新規）Method インターフェース、Result、レジストリ、画像の共通検証
  methods/fu2019/              （旧 decomp）既存ソルバ＋Method アダプタ
  methods/star2020/            （新規）STAR
  methods/jiep2017/            （新規）JieP
  capi/                        汎用 C API: idc_decompose(method, backend, params[], …)
src/intrinsic_decomp/
  core.py        Decomposition（結果型）、Method 抽象基底、as_float_image（共通検証）
  registry.py    register / get_method / method_names
  api.py         decompose(image, method="fu2019", backend="auto", params=None, workers=None)
  ops.py         NumPy 版の共通数値部品（Go の imgops と同じ式）
  _native.py     汎用 ctypes 呼び出し（手法名・パラメータ配列を渡すだけ）
  methods/fu2019.py star2020.py jiep2017.py   各手法の Params と NumPy 参照
  enhance.py metrics.py synthetic.py baselines.py images.py datasets.py errors.py
```

- **単一責任:** 画像検証は `core.as_float_image`（Python）と `method.ValidateImage`（Go）だけ。バックエンド解決は `api.py` だけ。ctypes は `_native.py` だけ。各手法モジュールは「パラメータの型と検証」「NumPy 参照」「Go に渡すパラメータ配列の並び」だけを持つ。
- **開放閉鎖:** 手法の追加は新モジュール＋レジストリ登録 1 行で済み、`api.py`・`_native.py`・`capi` の本体は触らない（SC-8）。
- **依存性逆転:** `api.py` と `capi` は具体的な手法ではなく `Method` 抽象に依存する。`enhance.py` は `Decomposition`（R と S）だけに依存し、手法を知らない。
- **KISS:** 新手法の Go 実装は float64・goroutine 並列の 1 系統（バックエンド名 `go`）。Fu のような 7 系統は作らない。新手法の重い処理は空間的に変わる重みの線形方程式（PCG）で、FFT 対角化ができないため、Fu 向けの FFT/AVX 部品は再利用できない。並列 PCG の内積と作用素適用を `par.For` で並列化し、最適化の比較は NumPy 参照 vs Go 1 ワーカー vs Go 4 ワーカーで行う。
- **DRY:** 重み付きラプラシアンと PCG は STAR と JieP で共有する。低照度強調は全手法共通の 1 関数（下記）。Go と Python の結果の型・履歴の形を共通にする。

**共通の結果（両言語）:** 反射率 R（H×W×3）、シェーディング S（H×W、灰色）、反復回数、収束フラグ、履歴（列名つき、1 反復 1 行。Fu は `eps_r, eps_s`、STAR/JieP は `rel_i, rel_r`）、使ったワーカー数。

**汎用 C API:**
- `idc_version()`, `idc_last_error()`
- `idc_method_info(method, out_nparams, out_nhist)`: 手法の存在確認とパラメータ数・履歴列数
- `idc_backend_available(method, backend)`
- `idc_decompose(method, backend, workers, img, h, w, params, nparams, r_out, s_out, hist_out, hist_cap, info_out[3])`。`hist_out` は列優先で `nhist × hist_cap`。`info_out` は反復回数・収束・ワーカー数。

**STAR（論文の式。Eq. 9, 10, 13, 16, Algorithm 2）:** RGB を HSV にし V = max_c I だけを分解する。O = V。
- 目的: min_{L,R} ||O − L⊙R||² + α||S₀⊙∇L||² + β||T₀⊙∇R||²（論文は照明を I と書くが、本書ではシェーディングと揃えて L と書く）。
- 構造・質感の重み（EMLV, Eq. 9）: S₀ = 1 / (|box3(∇L)|^γs + ε_w), T₀ = 1 / (|box3(∇R)|^γt + ε_w)。x, y 方向で別々。box3 は 3×3 平均。
- 更新（Eq. 13, 16）: L = (diag(R²) + α Gᵀ diag(S₀²) G)⁻¹ (R⊙O)、R = (diag(L²) + β Gᵀ diag(T₀²) G)⁻¹ (L⊙O)。G は前進差分（境界は Neumann、最終行・列の差分を 0）。重みは式どおり 2 乗で入る。
- 初期値 L₀ = R₀ = O^0.5。外側 Lo = 4 回で S₀, T₀ を作り直し、内側 K = 20 回まで交互更新。内側は rel_L ≤ ε または rel_R ≤ ε で打ち切る（論文の「or」）。
- 既定値（論文）: α = 0.001, β = 0.0001, γs = 1.5, γt = 0.5, ε = 0.01, K = 20, Lo = 4。ε_w（重みの分母の小定数）は論文に値がないため 0.01 とする（本書の選択。§2.4 に記録）。
- 出力: S = L、R_rgb = I_rgb ⊙ (R_v / (V + σ))（HSV で V だけを R_v に置き換えるのと同じ。色相と彩度を保つ）。

**JieP（論文の式。Eq. 1–3, 12, 13）:** 同じく V を分解する。O = V、明チャンネル B = max_{3×3}(max_c I) = max3(V)。
- 目的: ||L⊙R − O||² + α E_s(L) + β E_t(R) + λ||L − B||²。
- 形状事前（LVD）: E_s(L) = Σ_d Σ |∇_d L| / (|box3(∇_d L)| + ε_w)。IRLS で u_d = 1 / ((|∇_d L| + ε_w)(|box3(∇_d L)| + ε_w)) を重みにした 2 次形式に置き換える。**論文の重み式は抽出で崩れていたため、この u_d は本書の再構成（相対総変動 RTV と同型）であり、§2.4 と `docs/algorithm.md` に明記する。**
- 質感事前: E_t(R) = ||∇R||₁ を IRLS で v_d = 1 / (|∇_d R| + ε_w)。
- 更新（Eq. 12, 13）: L = (diag(R²) + α Σ_d D_dᵀ U_d D_d + λ Id)⁻¹ (R⊙O + λB)、R = (diag(L²) + β Σ_d D_dᵀ V_d D_d)⁻¹ (L⊙O)。重みは各反復の現在値から作る。
- 初期値 L₀ = O、R₀ = 1（論文の R₀ = O / L₀ と同じ）。K = 20 回まで、rel_L ≤ ε または rel_R ≤ ε で停止。
- 既定値（論文）: α = 0.001, β = 0.0001, λ = 0.25, ε = 0.01, r = 3。ε_w = 0.01（本書の選択）。
- 出力は STAR と同じ形（S = L、R_rgb = I_rgb ⊙ R_v / (V + σ)）。

**線形方程式（共有）:** A x = b、A = diag(a) + Σ_d D_dᵀ diag(w_d) D_d（a > 0、w_d ≥ 0）。対称正定値なので Jacobi 前処理付き共役勾配法（PCG）で解く。初期値は前回の解（ウォームスタート）。停止は ||r|| ≤ tol·||b||（既定 tol = 1e-6）か最大 2000 反復。JieP 論文も PCG で解く。

**低照度強調（全手法共通、`enhance.relight`）:** E = R ⊙ S^q、q = 1/γ、γ = 2.2（JieP 論文 §の強調手順）。R は各手法の RGB 反射率。STAR/JieP では HSV の V を R_v·L^q に置き換えるのと同じ式になる。Fu の論文 §4.3 の式 I / S^(1/γ)（= R ⊙ S^(1−1/γ)）とは指数が少し違う（0.455 と 0.545）。比較を公平にするため全手法で同じ q を使い、この違いを文書に書く。前回の `enhance.low_light` はこの関数に置き換える。

### 2.2 評価条件（手順 4 で固定し、以後チューニングで変えない）

- **低照度の合成縞テスト（SC-4）:** `synthetic.lowlight_stripes()`、H×W = 96×256、灰色。照明 L(x) = 0.05·8^(x/(W−1))（左 0.05 → 右 0.4、比 8）。反射率は幅 2 画素の縦縞で 0.45 と 0.9 を交互（比 2）。入力 I = R·L。各手法で分解し `relight` で強調した E の 3 チャンネル平均について:
  - 照明比 = mean(E の右 1/4 列) / mean(E の左 1/4 列)。入力は 4.79（四分位の平均どうしの比。端点の比は 8）、理想（R を完全に分けて S^q だけ圧縮）は大域ガンマと同じ ≈ 2.04（手順 3 で実測。作成時に書いた 8^(1/2.2) ≈ 2.57 は端点の比で、この指標の理想値ではなかったため手順 3 で訂正。閾値 3.0 は変えない）。
  - 暗部の縞コントラスト = 左 1/4 列で明縞の平均 / 暗縞の平均。入力は 2.03（照明の傾きの分だけ 2 からずれる）、理想は約 2.0、対照の大域ガンマ I^(1/2.2) は 2^(1/2.2) ≈ 1.37。
  - 判定（提案目標）: STAR・JieP がそれぞれ照明比 ≤ 3.0 かつ縞コントラスト ≥ 1.6。Fu と大域ガンマは比較用に測るだけ（基準なし）。
- **合成正解の 12 シーン（前回の `evaluation_scenes()`）:** 3 手法と B1, B2 の si-MSE（R, S）を測る。STAR/JieP には基準を設けない（目的が内在画像の正確さではなく低照度補正のため）。測定値として記録するだけ。
- **CGIntrinsics 4 枚（前回取得済み）:** 3 手法の si-MSE R を測るだけ。
- **自然画像（前回の CC0・パブリックドメイン 4 枚）:** 明るさを 0.25 倍・ガンマ 1.5 で暗くした低照度版を作り、3 手法と大域ガンマで強調した結果を並べる（目視用。数値基準なし）。
- **速度（SC-5）:** `skimage.transform.resize(images.load("coffee"), (480, 640))`（CC0、元は 400×600）を同じ低照度化（0.25 倍・ガンマ 1.5）で暗くした 640×480 画像。STAR/JieP は既定パラメータで 1 回実行の壁時計時間（3 回の中央値）。NumPy 参照、Go 1 ワーカー、Go 4 ワーカーを比べる。Fu は前回どおり 30 反復固定。

### 2.3 フェーズ概要

- **フェーズ 1 調査・設計（見積 0.5h）:** 現状の数値の控え、論文とライセンスの確認、NumPy 試作で PCG の反復数と実行時間を確かめる、評価条件の固定、設計の確定。
- **フェーズ 2 再設計と改名（見積 2h）:** パッケージ・モジュールの改名、Go と Python の手法インターフェース、Fu のアダプタ化、共通数値部品。
- **フェーズ 3 手法追加と評価（見積 2.5h）:** STAR・JieP（NumPy・Go）、共通の低照度強調、評価スクリプト、速度比較。
- **フェーズ 4 文書・ノートブック・リポジトリ改名（見積 1.5h）。**
- **フェーズ 5 検証と完了照合（見積 0.5h）。**

### 2.4 本書で決めた解釈・選択（論文に値がない、または読み取れない点）

| 項目 | 選択 | 理由 |
| :--- | :--- | :--- |
| STAR・JieP の ε_w | 0.01 | 論文は停止の ε = 0.01 と同じ記号を重みにも使っているが値を分けて書いていない |
| JieP の形状重み u_d | 1/((|∇L|+ε_w)(|box3(∇L)|+ε_w)) | 論文の式が抽出で崩れた。式 2 の相対偏差 |∇L| / |mean ∇L| の IRLS として再構成 |
| 境界 | Neumann（最終行・列の前進差分を 0） | 両論文の MATLAB 系実装で一般的。Fu は前回どおり周期境界のまま |
| 出力の RGB 反射率 | I_rgb ⊙ R_v / (V + σ) | HSV で V だけを置き換える処理と同じ |
| 強調の指数 | q = 1/2.2 を全手法共通 | 公平な比較のため。Fu 論文式との差を文書化 |
| シェーディングの下限 | L を σ = 1e-4 で下からクリップ | 割り算の保護のみ |
| 公式コード | 複製しない | STAR は README が License.txt を参照するが中身を確認できず、JieP のページは取得が制限された。論文の式から実装し、出典を明記する |

---

## 3. 作業チェックリスト

### フェーズ 1: 調査・設計フェーズ

### 手順 1: 現状の控え（テスト・Fu の一致度・速度）
- [x] 🖐 **操作**: `git status`、`just test`、`uv run python tmp/parity.py`（48×80・seed 13 の全バックエンド一致度）、`uv run python tmp/quickbench.py`（640×480 合成シーン・30 反復・4 ワーカー）を実行し、出力を作業記録に写す。作業書の記録は `tmp/wd2.py`（`tmp/wd.py` の対象を本書に替えた複製）で行う。
- [x] 🔎 **確認**: 作業ツリーが clean、Go テスト ok、pytest 76 passed、Fu の一致度と go-avx2 の時間が控えられている。
- [x] 🧪 **テスト**: 既存テスト一式（`just test`）。これがリファクタ後の回帰判定の基準になる。
- [x] 🛠 **エラー時対処**: `tmp/*.py` が無い場合は `benchmarks/bench.py --sizes 640x480` の go-avx2 行と `tests/test_backend_parity.py` の出力で代える。

### 手順 2: 論文 2 本の式とライセンスの確認
- [x] 🖐 **操作**: STAR・JieP 論文の式（§2.1 に転記済み）を作業記録の WebFetch 結果と照合し、公式コードのライセンスの確認可否を記録する。
- [x] 🔎 **確認**: §2.1 の式・既定値が論文と一致、§2.4 に再構成点が載っている。
- [x] 🧪 **テスト**: 調査のみ。追加予定テスト名を記録（`test_star.py`, `test_jiep.py`, `test_ops.py`）。
- [x] 🛠 **エラー時対処**: ページ取得が制限された場合は再試行を 1 回までにし、取得できない事実を §2.4 と最終報告に残す。

### 手順 3: NumPy 試作で実現性を確かめる
- [x] 🖐 **操作**: `tmp/proto_retinex.py` に STAR・JieP の最小試作（§2.1 の式、PCG 込み）を書き、320×240 の低照度画像と合成縞で実行し、PCG の反復数・総時間・縞テストの値を出す。
- [x] 🔎 **確認**: 両手法が NaN なく終わり、PCG が tol に届き、320×240 での NumPy 時間が 60 s 以下。
- [x] 🧪 **テスト**: 試作内で PCG の解を `numpy.linalg.solve`（8×8 画像の密行列）と比べ、相対誤差 ≤ 1e-6。
- [x] 🛠 **エラー時対処**: PCG が 2000 反復で届かない場合は前処理（Jacobi）の対角を確認し、それでも遅ければ作業記録に記録して手順 5 で tol を見直す（評価基準は変えない）。

### 手順 4: 評価条件の固定
- [x] 🖐 **操作**: §2.2 の条件と SC-2〜SC-5 の閾値を、試作の値を見たうえで変更せずに確定したことを作業記録に書く。
- [x] 🔎 **確認**: 作業記録に「評価条件固定」の行があり、以後 §2.2 を変えていない（`git diff` で確認）。
- [x] 🧪 **テスト**: 調査のみ。
- [x] 🛠 **エラー時対処**: 試作で基準が明らかに不適切と分かった場合でも基準は変えず、未達の可能性を作業記録に書く。

### 手順 5: 設計の確定と記録
- [x] 🖐 **操作**: §2.1 の構成・名前・C API で確定する旨と、試作から得た変更点（あれば）を作業記録に書く。
- [x] 🔎 **確認**: 作業記録に確定行がある。
- [x] 🧪 **テスト**: 調査のみ。
- [x] 🛠 **エラー時対処**: 試作で設計変更が必要なら §2.1 を直してから確定する。

### フェーズ 2: 再設計と改名

### 手順 6: Python パッケージとビルド周りの改名
- [x] 🖐 **操作**: `git mv src/intrinsic_fu src/intrinsic_decomp`、`pyproject.toml`（name, パッケージ、ruff）、`hatch_build.py`、`justfile`、`.gitignore`、テストと scripts/benchmarks/notebooks の import を `intrinsic_decomp` に置換し、共有ライブラリ名を `libintrinsicdecomp.so` にする。
- [x] 🔎 **確認**: `rg -n "intrinsic_fu|libintrinsicfu" --glob '!temp/**' --glob '!docs/*.pdf'` が 0 件（ノートブック出力と旧作業書を除く）。
- [x] 🧪 **テスト**: `uv sync && just test-py` が 76 passed（改名だけで挙動不変）。
- [x] 🛠 **エラー時対処**: hatch フックが古い出力先を探す場合は `hatch_build.py` の出力パスを確認。`uv sync` 後も import できない場合は `.venv` を消して再同期。

### 手順 7: Go モジュールの改名と `decomp` → `methods/fu2019`
- [x] 🖐 **操作**: `go.mod` の module を新パスにし、全 import を置換、`git mv go/decomp go/methods/fu2019` でパッケージ名を `fu2019` に、C API 接頭辞を `idc_` に変える（中身はまだ Fu 専用のまま）。
- [x] 🔎 **確認**: `go vet ./...` 成功、`rg -n "intrinsic_image_fu_sandbox|ifu_" go src` が 0 件。
- [x] 🧪 **テスト**: `just test` が全成功（Go と Python）。
- [x] 🛠 **エラー時対処**: import の取りこぼしは `go build ./...` のエラー行から直す。

### 手順 8: Go `method` パッケージ（インターフェース・レジストリ・共通検証）
- [x] 🖐 **操作**: `go/method/method.go` に `Method` インターフェース（Name, NumParams, HistoryNames, Backends, Available, Decompose）、`Result`、`Register/Lookup/Names`、`ValidateImage` を作り、`method_test.go` を先に書く。
- [x] 🔎 **確認**: 重複登録・未知の名前・不正な画像（大きさ、値域、NaN）がエラーになる。
- [x] 🧪 **テスト**: `go test ./method` が最初は失敗（未実装）→実装後に成功。
- [x] 🛠 **エラー時対処**: 登録の初期化順の問題は、レジストリを `capi` の明示呼び出し（`init` を使わない `RegisterAll`）にして避ける。

### 手順 9: Fu の Method アダプタと汎用 C API
- [x] 🖐 **操作**: `go/methods/fu2019/method.go` でパラメータ配列（11 個: 9 実数＋max_iter＋sparsity）を `Params` に写すアダプタを作り、`capi/main.go` を §2.1 の汎用 C API に置き換える。
- [x] 🔎 **確認**: `idc_method_info("fu2019")` が 11 個・履歴 2 列を返す。
- [x] 🧪 **テスト**: `go test ./methods/fu2019` に `TestMethodAdapterMatchesDecompose`（アダプタ経由と直接呼び出しの結果が完全一致）を先に追加し、失敗→成功。
- [x] 🛠 **エラー時対処**: パラメータ配列の長さ違いは明示エラーにする（暗黙の既定値で埋めない）。

### 手順 10: Python の core・registry・汎用 `_native`・`api` と Fu モジュール
- [x] 🖐 **操作**: `core.py`（Decomposition, Method 抽象, as_float_image）、`registry.py`、`methods/fu2019.py`（旧 `_params.py`＋`reference.py`）、汎用 `_native.py`、`api.decompose(image, method=, backend=, params=, workers=)` を作る。旧モジュールは削除し、テストを新 API に合わせて書き換える。
- [x] 🔎 **確認**: `decompose(img)` の既定が Fu（auto バックエンド）で前回と同じ結果。
- [x] 🧪 **テスト**: 新規 `tests/test_api.py`（未知の手法・未知のバックエンド・パラメータ型違いが例外、`method_names()` が 3 手法を返すのは手順 16 後なのでここでは fu2019 のみ）を先に書いて失敗→成功。既存テストは全成功、`tests/test_backend_parity.py` の一致度が手順 1 と同じ。
- [x] 🛠 **エラー時対処**: 結果フィールド名の変更（`eps_r` → `history["eps_r"]`）で落ちるテスト・ノートブックは新しい名前に直す。

### 手順 11: 共通数値部品（Go `imgops`、Python `ops.py`）
- [x] 🖐 **操作**: Neumann 前進差分と随伴、3×3 箱平均・最大（端は複製）、`WeightedLaplacian`（A x = a⊙x + Σ D_dᵀ(w_d⊙D_d x)）、並列 PCG、`ValueChannel`（V = max_c）を Go と NumPy で同じ式で書く。
- [x] 🔎 **確認**: Go と NumPy の各関数が同じ入力で一致（≤ 1e-12）。
- [x] 🧪 **テスト**: `go test ./imgops`（随伴性 <Dx, y> = <x, Dᵀy>、PCG と密行列ソルバの一致、並列と直列の一致）、`tests/test_ops.py`（同内容の NumPy 版）を先に書いて失敗→成功。
- [x] 🛠 **エラー時対処**: PCG の並列内積は分割ごとの部分和を固定順に足して決定的にする。

### 手順 12: 再設計のコミットと push
- [x] 🖐 **操作**: `just test && just lint` の後、目的別に 2 コミット程度（改名、インターフェース化）に分けて push。
- [x] 🔎 **確認**: `git ls-remote origin main` が HEAD と一致。
- [x] 🧪 **テスト**: just test / just lint 成功。
- [x] 🛠 **エラー時対処**: 失敗したら push しない。

### フェーズ 3: 手法追加と評価

### 手順 13: STAR の NumPy 参照
- [x] 🖐 **操作**: `src/intrinsic_decomp/methods/star2020.py`（Params, validate, 参照実装, 登録）を書く。
- [x] 🔎 **確認**: 低照度画像で NaN なし、R·S が V を近似（再構成誤差 mean|R_v·L − V| ≤ 0.05）。
- [x] 🧪 **テスト**: `tests/test_star.py`（パラメータ検証、出力の形と値域、再構成、照明の平滑性: L の勾配エネルギーが V より小さい）を先に書いて失敗→成功。
- [x] 🛠 **エラー時対処**: 発散したら重みの 2 乗・PCG の tol を確認する。

### 手順 14: STAR の Go 実装
- [x] 🖐 **操作**: `go/methods/star2020/` に Method 実装と登録、`capi` の `RegisterAll` に 1 行追加。
- [x] 🔎 **確認**: NumPy と mean|ΔR|, |ΔS| ≤ 1e-6（SC-3）。
- [x] 🧪 **テスト**: `go test ./methods/star2020`（パラメータ検証、ワーカー数で結果が変わらない）、`tests/test_backend_parity.py` に STAR を追加して失敗→成功。
- [x] 🛠 **エラー時対処**: 不一致は 1 反復目の L, R を両言語で出して差の出る演算を特定する。

### 手順 15: JieP の NumPy 参照
- [x] 🖐 **操作**: `methods/jiep2017.py` を書く。
- [x] 🔎 **確認**: 手順 13 と同じ観点。
- [x] 🧪 **テスト**: `tests/test_jiep.py` を先に書いて失敗→成功（λ を大きくすると L が B に近づく、も追加）。
- [x] 🛠 **エラー時対処**: 手順 13 と同じ。

### 手順 16: JieP の Go 実装
- [x] 🖐 **操作**: `go/methods/jiep2017/` と登録 1 行。
- [x] 🔎 **確認**: SC-3。`method_names()` が 3 手法。
- [x] 🧪 **テスト**: Go テスト、パリティテストに JieP を追加して失敗→成功、`tests/test_api.py` の 3 手法確認。
- [x] 🛠 **エラー時対処**: 手順 14 と同じ。

### 手順 17: 低照度強調の共通化
- [x] 🖐 **操作**: `enhance.relight(decomposition, gamma=2.2)` と `enhance.global_gamma(image, gamma)`（対照）を作り、`low_light` を削除。`synthetic.lowlight_stripes()` と `synthetic.darken(image, scale=0.25, gamma=1.5)` を追加。
- [x] 🔎 **確認**: 完全な分解（R, S が正解）を入れると縞テストの照明比が 8^(1/2.2)、縞コントラストが 2.0 になる。
- [x] 🧪 **テスト**: `tests/test_enhance.py` を書き換え（正解分解での理論値、対照の理論値 1.37、gamma の検証）、失敗→成功。
- [x] 🛠 **エラー時対処**: 値域外は `relight` の中で [0, 1] にクリップし、クリップしたことを docstring に書く。

### 手順 18: 低照度評価スクリプト
- [x] 🖐 **操作**: `benchmarks/eval_lowlight.py` を作り、§2.2 の縞テスト（3 手法＋対照）と 12 シーン・CGIntrinsics の si-MSE を `docs/lowlight_eval.json` に書く。`justfile` に `eval-lowlight` を足す。
- [x] 🔎 **確認**: JSON に全手法の値と判定（SC-4）がある。
- [x] 🧪 **テスト**: `tests/test_eval_smoke.py` に縮小版（小さい画像・少ない反復）の実行を追加して失敗→成功。
- [x] 🛠 **エラー時対処**: CGIntrinsics が無い環境では明示的に「skip（データなし）」と JSON に書く（黙って省かない）。

### 手順 19: 手法別の速度比較
- [x] 🖐 **操作**: `benchmarks/bench.py` に `--methods` を足し、§2.2 の条件で 3 手法 × バックエンド（Fu は従来の 7、STAR/JieP は numpy・go 1 ワーカー・go 4 ワーカー）を測り `docs/benchmark_methods.{json,md}` に書く。Fu の `docs/benchmark.*` も再測定。
- [x] 🔎 **確認**: SC-2 の go-avx2 時間、SC-5 の速度比が表にある。
- [x] 🧪 **テスト**: `tests/test_bench_smoke.py` に `--methods` の縮小実行を追加して失敗→成功。
- [x] 🛠 **エラー時対処**: 測定が揺れる場合は 3 回の中央値で記録し、他の重い処理を止めて測り直す。

### 手順 20: 手法追加のコミットと push
- [x] 🖐 **操作**: STAR・JieP・強調・評価を目的別にコミットして push。
- [x] 🔎 **確認**: `git ls-remote origin main` が HEAD と一致。
- [x] 🧪 **テスト**: just test / just lint 成功。
- [x] 🛠 **エラー時対処**: 失敗したら push しない。

### フェーズ 4: 文書・ノートブック・リポジトリ改名

### 手順 21: 文書の更新
- [x] 🖐 **操作**: `docs/architecture.md`（構成図、SOLID/KISS/DRY の対応、手法の追加手順）を新規作成、`docs/algorithm.md` に STAR・JieP の式・解釈・出典、`README.md` を 3 手法・新名前で書き直す。
- [x] 🔎 **確認**: 追加手順が「Go パッケージ 1 つ＋登録 1 行、Python モジュール 1 つ＋登録 1 行」で書かれ、STAR/JieP の実差分と一致（SC-8）。
- [x] 🧪 **テスト**: 文書のみ。README のコマンドを 1 つずつ実行して動くことを確認。
- [x] 🛠 **エラー時対処**: 実差分が追加手順より多い場合は、その差分を共通化してから文書を書く。

### 手順 22: ノートブックの更新と実行
- [x] 🖐 **操作**: `notebooks/build_notebook.py` を新 API・新名前に直し、節を追加（手法の一覧と構成、STAR/JieP の分解、低照度の縞テストと自然画像・CGIntrinsics での比較、手法別速度）。`intrinsic_decomp_demo.ipynb` として生成・実行。
- [x] 🔎 **確認**: エラー出力なし、図が出ている、観察文は図を見てから書く。
- [x] 🧪 **テスト**: `tests/test_notebook_outputs.py` を新ファイル名・新しい節数に合わせて先に更新し失敗→成功。
- [x] 🛠 **エラー時対処**: 実行時間が長い場合は notebook 内の画像を縮小する（評価スクリプトの条件は変えない）。

### 手順 23: PDF の再生成
- [x] 🖐 **操作**: `just pdf` で `docs/intrinsic_decomp_demo.pdf` を作り、旧 PDF を削除。数ページを画像化して目視確認。
- [x] 🔎 **確認**: 日本語・図・表が崩れていない。
- [x] 🧪 **テスト**: `pdfinfo` でページ数 ≥ 16。
- [x] 🛠 **エラー時対処**: LaTeX エラーは前回同様、出力の特殊文字（&, _）を確認する。

### 手順 24: 文書・ノートブックのコミットと push
- [x] 🖐 **操作**: コミットして push。
- [x] 🔎 **確認**: ls-remote が HEAD と一致。
- [x] 🧪 **テスト**: just test 成功。
- [x] 🛠 **エラー時対処**: 失敗したら push しない。

### 手順 25: GitHub リポジトリの改名
- [x] 🖐 **操作**: `gh api -X PATCH repos/yuki-inaho/intrinsic_image_fu_sandbox -f name=intrinsic_decomp_sandbox`、新しい名前をセッションに追加（`add_repo`）、`git remote set-url origin https://github.com/yuki-inaho/intrinsic_decomp_sandbox`。
- [x] 🔎 **確認**: `gh api repos/yuki-inaho/intrinsic_decomp_sandbox --jq .full_name` が新しい名前を返す。
- [x] 🧪 **テスト**: `git ls-remote origin main` が HEAD と一致。
- [x] 🛠 **エラー時対処**: API が拒否されたら改名せず、拒否の内容と利用者が GitHub の Settings で行う手順を報告する（コード側の改名は済んでいるので作業は続ける）。

### 手順 26: 新 URL の反映と新しいクローンでの確認
- [x] 🖐 **操作**: README・pyproject の URL を新しい名前にしてコミット・push。`/tmp/fresh` に新 URL で clone し `uv sync && just test`。
- [x] 🔎 **確認**: 新しいクローンで全テスト成功。
- [x] 🧪 **テスト**: just test。
- [x] 🛠 **エラー時対処**: clone できない場合は手順 25 の add_repo を確認する。

### フェーズ 5: 検証と完了照合

### 手順 27: 全テストと品質チェック
- [x] 🖐 **操作**: `just test`、`just lint`、`git diff --check`。
- [x] 🔎 **確認**: すべて成功。
- [x] 🧪 **テスト**: 同上。
- [x] 🛠 **エラー時対処**: 失敗は直してから次へ。

### 手順 28: 成果判定（SC-2〜SC-5, SC-8）
- [x] 🖐 **操作**: `docs/lowlight_eval.json`、`docs/benchmark_methods.json`、パリティテストの出力、STAR/JieP 追加の差分ファイル一覧を見て判定を作業記録に書く。
- [x] 🔎 **確認**: 各 SC に達成・未達が書かれている。未達は未達のまま残す。
- [x] 🧪 **テスト**: なし（判定）。
- [x] 🛠 **エラー時対処**: 未達の場合も基準は変えず、原因の見立てを書く。

### 手順 29: 完了照合・最終 push
- [x] 🖐 **操作**: §8 を書き、作業書をコミットして push。
- [x] 🔎 **確認**: ls-remote が HEAD と一致。
- [x] 🧪 **テスト**: just test 成功の記録がある。
- [x] 🛠 **エラー時対処**: 失敗したら push しない。

---

## 4. 作業に使用するコマンド参考情報

### 基本的な開発ワークフロー

```bash
cd /home/claude/intrinsic_image_fu_sandbox   # ローカルのパスは改名後も同じ
uv sync                      # 依存同期（hatch のフックが Go 共有ライブラリを作る）
just build-go                # Go 共有ライブラリだけ再ビルド
```

### テストと品質管理

```bash
just test                    # go test ./... と uv run pytest -q
just lint                    # ruff check / ruff format --check / go vet / gofmt
uv run pytest tests/test_backend_parity.py -q
```

### 特定機能の実行・デバッグ例

```bash
uv run python -c "import intrinsic_decomp as d; print(d.method_names(), d.available_backends('star2020'))"
just eval-lowlight           # docs/lowlight_eval.json
just bench                   # docs/benchmark.* と docs/benchmark_methods.*
just notebook && just pdf    # ノートブック実行と PDF
```

---

## 6. 完了の定義

*作業が最後まで完了したら `[ ]` を `[x]` にしつつ、作業が本当に完了したかをチェックします*

精度・安定性・速度などが要求に含まれる場合は、ユーザー成果の合格条件を独立した項目にする。実装・実験の実行・失敗の記録・文書レビューの完了だけで、その項目をチェックしない。調査・計画だけの依頼では、今回の計画書の完了条件と、後続実装・品質の未実行条件を明確に分ける。数値には「要求」「提案目標」「実測」の別を付け、比較対象・入力・分母・除外・単位・計時範囲を示す。画像や時系列の選定方法を先に固定し、未知・欠測・失敗も母集団に残す。

- [x] 観点1 (TR-1, SC-1): 3 手法（fu2019, star2020, jiep2017）が `intrinsic_decomp.decompose()` で動き、未知の手法・バックエンドは例外になる（テストあり）。
- [x] 観点2 (TR-4, SC-2): Fu の一致度が前回から悪化せず、go-avx2 の時間が前回 0.392 s の ±20% 以内（提案目標）。
- [x] 観点3 (TR-2, SC-3): STAR・JieP の Go と NumPy が mean|ΔR|, |ΔS| ≤ 1e-6 で一致（提案目標）。
- [x] 観点4 (TR-5): STAR・JieP の式・解釈・出典・公式コードを複製していない旨が `docs/algorithm.md` にある。
- [ ] 観点5 (TR-6, SC-4): 縞テストで STAR と JieP がそれぞれ照明比 ≤ 3.0 かつ縞コントラスト ≥ 1.6（提案目標）。
- [x] 観点6 (TR-7, SC-5): 640×480 で STAR・JieP の Go 4 ワーカーが NumPy の 3 倍以上速い（提案目標）。
- [x] 観点7 (TR-3, SC-6): GitHub リポジトリが新しい名前になり、Python・Go・ライブラリ・C API・ノートブック・PDF の名前が §2.1 の表どおり。
- [x] 観点8 (TR-8, SC-7): 実行済みノートブックと PDF に 3 手法の分解・低照度強調・速度の比較がある。
- [x] 観点9 (TR-1, SC-8): `docs/architecture.md` の追加手順と STAR/JieP の実差分が一致する。
- [x] 観点10 (TR-10): `just test` と `just lint` が成功し、新しい名前の `origin/main` に複数回に分けた push がある。
- [x] 観点11: 本書の全手順に作業記録があり、§8 完了照合がある。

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
| 2026-12-21 | 19:12:38 JST | Claude Code | 依頼受領（SOLID/KISS/DRY で作り直し、2 手法追加、リポジトリ名・モジュール名の変更。貼り付け調査メモ付き） | メモ内のリンク・数値は検証前の資料として扱う |
| 2026-12-21 | 19:14 頃 JST | Claude Code | 論文取得の試み | `curl` は arxiv.org・openaccess.thecvf.com ともプロキシが 403。WebFetch で STAR（arXiv 1906.06690）と JieP（CVF）の本文から式・既定値を取得。JieP の形状重みの式は抽出で崩れていた |
| 2026-12-21 | 19:15 頃 JST | Claude Code | 公式コードのライセンス確認 | STAR-TIP2020: README は License.txt を参照、一覧に見えず内容未確認。JieP: GitHub ページ取得が取得サービスの上限で 2 回とも失敗。→ どちらのコードも複製せず論文の式から実装する |
| 2026-12-21 | 19:17:16 JST | Claude Code | 本作業書を作成（write-workdoc-uv） | `temp/workdoc_Dec21-2026_multi_method_refactor.md` |
| 2026-12-21 | 19:20 頃 JST | Claude Code | review-written-workdoc による自己レビュー（review-and-fix） | 初回 PASS_WITH_NOTES。Major: 速度評価の画像 `images.coffee()` は存在しない関数で 400×600 → `resize(images.load("coffee"), (480, 640))` に修正。Minor: 手順 1 の補助スクリプトの条件と記録用 `tmp/wd2.py` を明記。残存: JieP 形状重みは再構成（§2.4 で明示済み）、SC-4 の閾値は提案目標であり未達の可能性あり |
| 2026-12-21 | 19:20:44 JST | Claude Code | start-work-with-docs 開始（Claude Code / Claude Opus 5.5）。作業書 /home/claude/intrinsic_image_fu_sandbox/temp/workdoc_Dec21-2026_multi_method_refactor.md。AGENTS.md/CODEX.md/CLAUDE.md なし | フェーズ1開始 |
| 2026-12-21 | 19:21:43 JST | Claude Code | 手順1: 現状の控え（git status / just test / tmp/parity.py / tmp/quickbench.py） | ✅ 作業ツリーは新作業書のみ未追跡。Go ok、pytest 76 passed。一致度 mean|ΔR|: naive/parallel 1.16e-14、soa64 1.34e-14、soa32 1.13e-6、avx2 5.97e-7、avx512 6.54e-7（全 36 反復）。640×480・30 反復: numpy 2.386 s, naive 9.960, parallel 3.811, soa64 1.505, soa32 1.262, avx2 0.428, avx512 0.471（前回 docs の 0.392 との差は測定揺れ。SC-2 の基準は前回値 0.392 s ±20% のまま） |
| 2026-12-21 | 19:21:48 JST | Claude Code | 手順2: STAR・JieP の式とライセンス確認（WebFetch 結果と §2.1・§2.4 の照合） | ✅ STAR: Eq.9（EMLV、3×3、γs=1.5>1, γt=0.5<1）、Eq.10、Eq.13/16、I0=R0=O^0.5、K=20・L=4、ε=1e-2、α=1e-3, β=1e-4、V チャンネル。JieP: E=||IR−S||²+αEs+βEt+λEl、B=max_Ω max_c、IRLS、Eq.12/13、PCG、I0=S、α=1e-3, β=1e-4, λ=0.25, ε=1e-2, r=3、γ=2.2。§2.1 と一致。形状重みは再構成（§2.4）。コードは複製しない。追加予定テスト: test_ops.py, test_star.py, test_jiep.py, test_api.py |
| 2026-12-21 | 19:23:59 JST | Claude Code | 手順3: NumPy 試作 tmp/proto_retinex.py（STAR・JieP・PCG・縞テスト・暗くした coffee 240×320）と重み 2 乗の確認 tmp/proto_star_var.py | ✅ PCG と密行列ソルバの相対誤差 6.6e-12。縞テスト（照明比/縞コントラスト）: 入力 4.79/2.03、大域ガンマ 2.04/1.38、STAR 3.35/1.93（6 反復、PCG 計 1421 回、0.54 s）、JieP 2.05/1.85（7 反復、515 回、0.19 s）。coffee 240×320: STAR 3.33 s・JieP 1.37 s、NaN なし、再構成誤差 0.0011。気づき: STAR は論文 Eq.10 どおり重みを 2 乗すると暗い画像で L がほぼ一定（0.26–0.31）になる。2 乗しない版は L の変化が大きい（0.08–0.34）が縞テストの照明比は 3.13 で同程度。論文どおり 2 乗を採用（§2.4）。STAR の照明比は SC-4 の 3.0 を超える見込み。§2.2 の理想値の記述（2.57）は指標の取り方と合わない誤りだったので 2.04 に訂正（閾値は不変） |
| 2026-12-21 | 19:24:03 JST | Claude Code | 手順4: 評価条件の固定（§2.2、SC-2〜SC-5） | ✅ 閾値は作成時のまま固定（照明比 ≤ 3.0・縞コントラスト ≥ 1.6、Go 4 ワーカー ≥ NumPy の 3 倍、Fu 一致度・go-avx2 ±20%）。変更は §2.2 の理想値の説明文の訂正のみ。STAR の照明比が未達になる可能性を記録（試作 3.35） |
| 2026-12-21 | 19:24:03 JST | Claude Code | 手順5: 設計の確定 | ✅ §2.1 の構成・名前・汎用 C API で確定。試作による設計変更なし（STAR 重みは論文どおり 2 乗、JieP の R は 1 を超えうるがクリップしない） |
| 2026-12-21 | 19:24:03 JST | Claude Code | フェーズ1完了・フェーズ2開始 | - |
| 2026-12-21 | 19:24:30 JST | Claude Code | 手順6: Python パッケージ改名（git mv src/intrinsic_fu→src/intrinsic_decomp、pyproject/hatch_build/justfile/.gitignore/tests/scripts/benchmarks/notebook 生成器/docs の置換、.venv 作り直し） | ✅ uv sync で libintrinsicdecomp.so を生成、pytest 76 passed。残る intrinsic_fu はノートブック名 intrinsic_fu_demo（手順 22 で改名）と実行済み .ipynb の出力のみ |
| 2026-12-21 | 19:24:50 JST | Claude Code | 手順7: Go モジュール改名（go.mod と全 import）、git mv go/decomp→go/methods/fu2019（package fu2019）、C API 接頭辞 ifu_→idc_（Go と Python） | ✅ go vet / go build 成功、just test: Go 全 ok・pytest 76 passed。go/src/tests に旧モジュールパス・ifu_ なし |
| 2026-12-21 | 19:25:31 JST | Claude Code | 手順8: go/method（Method インターフェース、Registry、History、Result、CheckBackend、ValidateImage、ValidateParams、IntParam、Workers）を method_test.go 先行で作成 | ✅ 先に go test ./method が undefined で失敗→実装後 ok、go vet ok。レジストリは init を使わず値として持ち、capi が明示的に登録する |
| 2026-12-21 | 19:26:46 JST | Claude Code | 手順9: fu2019.Method アダプタ（params 11 個、ParamsVector）と method_test.go（先に undefined で失敗→成功）、汎用 C API（idc_method_names/method_info/backends/history_names/backend_available/decompose、registry.go に登録 1 行）。fu2019 の画像検証を method.ValidateImage に置換（DRY） | ✅ go test ./... ok、go vet ok。idc_method_info(fu2019)=11 params・2 列、未知の手法はエラー文に既知の名前を列挙 |
| 2026-12-21 | 19:29:07 JST | Claude Code | 手順10: Python core.py（RawResult, Decomposition, ParamsBase, Method 抽象, as_float_image）、registry.py、errors.py（UnknownMethodError 追加）、汎用 _native.py、api.py（decompose(image, method, *, params, backend, workers)、backends/available_backends）、methods/fu2019.py（旧 _params.py＋reference.py を統合、Fu2019Params）、methods/__init__.py（登録 1 行）。tests: test_reference→test_fu2019、test_native 書き換え、test_api 新規。benchmarks の呼び出しを新 API に | ✅ pytest 84 passed、ruff 通過。一致度は手順 1 と同一（naive 1.16e-14 … avx512 6.54e-7、36 反復）。TDD 順序の逸脱: test_api.py は実装の後に書いた（記録として残す）。結果のフィールドは eps_r/eps_s → history[name] に変更 |
| 2026-12-21 | 19:30:53 JST | Claude Code | 手順11: 共通数値部品 go/imgops（DX/DY/DXT/DYT、Box3/Max3、ValueChannel、WeightedLaplacian.Apply/Diagonal（融合ステンシル）、並列 PCG（行ごとの部分和で決定的））と src/intrinsic_decomp/ops.py（同じ式・同じ停止則）。テストを先に書いて undefined/収集エラーで失敗→成功。Fu の _rel_change を ops.rel_change に統合（DRY） | ✅ go test ./imgops ok（随伴性、境界、対称性と対角、PCG と密行列ソルバ ≤1e-9、1/4 ワーカーで反復数と解がビット一致、b=0）、tests/test_ops.py 7 passed、全 pytest 91 passed。Go と NumPy は同じ入力・同じ期待値（box3 角 24/9 など）で検証 |
| 2026-12-21 | 19:31:10 JST | Claude Code | 手順12: 再設計のコミットと push（just test / just lint の後） | ✅ 2 コミット（08351fe 改名、c945c21 インターフェース化と共通部品）。ls-remote が HEAD と一致 |
| 2026-12-21 | 19:31:10 JST | Claude Code | フェーズ2完了・フェーズ3開始 | - |
| 2026-12-21 | 19:32:17 JST | Claude Code | 手順13: STAR の NumPy 参照（methods/star2020.py、共有部品 methods/_retinex.py: alternate と rgb_result）、登録 1 行、synthetic.lowlight_stripes（手順 17 予定分を前倒し。テストが使うため） | ✅ tests/test_star.py 12 passed（既定値、パラメータ検証 6 種、形・値域・履歴、V の再構成誤差 < 5%、照明の勾配エネルギーが入力より小さい、RGB 反射率で色相保持、縞信号）。テストは実装より先に書いたが、実装前の失敗は実行していない（import できない状態） |
| 2026-12-21 | 19:33:15 JST | Claude Code | 手順14: STAR の Go 実装（go/methods/star2020、共有 go/methods/internal/retinex: Loop・RGBResult・RelChange・Floor）、capi/registry.go に登録 1 行、tests/test_backend_parity.py を (手法, バックエンド) の表に一般化 | ✅ star_test.go を先に書いて undefined で失敗→成功（パラメータ検証 6 種、1/4 ワーカーでビット一致）。NumPy との一致: 0.3 倍に暗くした 3 画像で mean|ΔR| 8.5e-17〜9.9e-17、mean|ΔS| ≈1.8e-16、反復数一致（SC-3 の 1e-6 を満たす） |
| 2026-12-21 | 19:33:51 JST | Claude Code | 手順15: JieP の NumPy 参照（methods/jiep2017.py、_retinex の alternate/rgb_result を共有）と登録 1 行、tests/test_jiep.py（実装より先に作成） | ✅ 10 passed（既定値、パラメータ検証 5 種、形・値域・履歴、V の再構成 < 5%、λ を大きくすると L が明チャンネル B に近づく（誤差 < 5%）、縞信号） |
| 2026-12-21 | 19:35:16 JST | Claude Code | 手順16: JieP の Go 実装（go/methods/jiep2017、jiep_test.go 先行）と capi 登録 1 行、パリティ表に追加。method に NonNegative/Positive/FirstError を足し STAR の検証もこれに統一（DRY）、retinex の単体テスト追加、Python の公開名は methods.__all__ から自動で出す形に（手法追加時に __init__.py を触らない）。ruff E741 対策で変数 l を ill に改名 | ✅ go test 全 ok。NumPy との一致: mean|ΔR| 1.2e-16〜1.3e-16、mean|ΔS| ≈3.3e-17、反復数一致（SC-3）。method_names() = fu2019, star2020, jiep2017。pytest 116 passed、ruff 通過 |
| 2026-12-21 | 19:36:15 JST | Claude Code | 手順17: enhance.relight(分解, γ)（E = R⊙S^(1/γ)、手法に依存せず R と S だけを使う Protocol）と対照 enhance.global_gamma、low_light を削除。synthetic.darken、metrics.lowlight_stripe_metrics を追加。tests/test_enhance.py を先に書き換えて 7 件失敗→成功 | ✅ 正解分解（96×256）: 照明比 2.037・縞 2.015、大域ガンマ: 2.037・1.381、入力: 4.786・2.033。初回テストは縞の期待値を 2.0 ちょうどにしていて失敗（照明の傾きで 2.015 になる）→範囲 2.0–2.1 に直した。3 手法とも暗い画像を明るくする（平均 1.5 倍超）。pytest 121 passed |
| 2026-12-21 | 19:37:21 JST | Claude Code | 手順18: benchmarks/eval_lowlight.py（縞テスト・12 シーン・CGIntrinsics）、just eval-lowlight、tests/test_eval_smoke.py に縮小版（スクリプトの後に書いた）。docs/lowlight_eval.json を生成（29 s） | ✅ 縞テスト（照明比/縞コントラスト）: 入力 4.79/2.03、大域ガンマ 2.04/1.38、fu2019 3.80/1.41（64 反復）、star2020 3.35/1.93（6 反復）、jiep2017 2.05/1.85（7 反復）。判定: JieP は目標達成、STAR は照明比が 3.0 を超えて未達（縞は保持）。12 シーンの si-MSE R 中央値: fu 0.00430, STAR 0.00402, JieP 0.00840, B1 0.01061, B2 0.00859。CGIntrinsics si-MSE R: fu/STAR/JieP = 0.048/0.041/0.065, 0.098/0.096/0.076, 0.033/0.033/0.062, 0.047/0.051/0.099 |
| 2026-12-21 | 19:47:18 JST | Claude Code | 手順19: 手法別の速度比較。§2.2 どおりの条件を、bench.py に --methods を足す代わりに別スクリプト benchmarks/bench_methods.py（単一責任のため。計測条件は §2.2 のまま）にし、just bench が両方を実行。tests/test_bench_smoke.py に縮小版。just bench を実行（コミット ffe5353 の Go ライブラリ。計測中に作業ツリーで変えたのは文書・docstring・ノートブック生成器のみで、bench は dirty と記録） | ✅ Fu 640×480・30 反復: numpy 1.977 s、go-naive 9.198、go-parallel 2.547、go-soa64 0.945、go-soa32 0.814、go-avx2 0.331（前回 0.392 の ±20% 以内 → SC-2 速度 OK）、go-avx512 0.366。手法別（暗くした coffee 640×480、既定パラメータ）: fu2019 numpy 4.12 s / go-avx512 1w 1.54 / 4w 0.68（59 反復）、STAR numpy 20.95 / go 1w 9.80 / 4w 4.43（7 反復、4.7×）、JieP numpy 7.76 / go 1w 3.58 / 4w 1.58（6 反復、4.9×）→ SC-5 達成。注: NumPy 参照も BLAS の内積でおよそ 4 コアを使っていた（ps で 377%） |
| 2026-12-21 | 19:47:49 JST | Claude Code | 手順20: 手法追加のコミットと push（0869030 STAR・JieP、ffe5353 強調・評価・速度スクリプト、f6aff48 設計文書とベンチ結果） | ✅ ls-remote = f6aff48。コミット時点のツリーで pytest は通過（ノートブック改名のテスト変更は未コミットで手順 24 に含める） |
| 2026-12-21 | 19:47:49 JST | Claude Code | フェーズ3完了・フェーズ4開始 | - |
| 2026-12-21 | 19:49:15 JST | Claude Code | 手順21: docs/architecture.md 新規（層と依存の向き、SOLID/KISS/DRY の対応、決定性、手法の追加手順、C API 表）、docs/algorithm.md に star2020・jiep2017 の節（式、選択した点、公式コードを複製していない旨）、README.md を 3 手法・新しい名前で書き直し | ✅ 追加手順と実差分の照合: 0869030 の差分は手法ごとの Go パッケージ＋registry.go 1 行（2 手法で 4 行）、Python モジュール＋methods/__init__.py（import・register・__all__）。api.py/_native.py/capi/main.go/enhance.py は不変。同じコミットに共有部品と __init__ の一度きりの変更が入ったことを architecture.md に明記。README のコマンドは手順 26 の新しいクローンで実行して確認する。論文の著者名は確認できた筆頭著者だけを書いた（et al.） |
| 2026-12-21 | 19:50:11 JST | Claude Code | 手順22: notebooks/build_notebook.py を新 API・新しい名前に直し、§8 を relight に、§11–15（手法一覧と構成、STAR/JieP の式と読み方、3 手法の分解比較、低照度強調の比較、手法別速度）を追加。tests/test_notebook_outputs.py を先に更新（新ファイル名・15 節・3 手法と relight/global_gamma/benchmark_methods.json の出現）。just notebook で実行（EXIT 0、48 セル）。観察文は図と数値を見てから書き、生成器と実行済みノートブックの両方に同じ文を入れた（ソース一致を確認） | ✅ test_notebook_outputs 3 passed。図を見て、確認していない記述（ノイズの増幅）は削除。§14 で fu2019 と STAR が暗いまま残る理由（S の倍率が画像の明るさに結び付かない）を記録 |
| 2026-12-21 | 19:50:59 JST | Claude Code | 手順23: just pdf → docs/intrinsic_decomp_demo.pdf（旧 intrinsic_fu_demo.pdf は削除）。pdftoppm で全 24 ページを縮小画像にして目視 | ✅ 24 ページ（≥ 16）。日本語、数式（STAR/JieP の式と表）、図、表は崩れていない |
| 2026-12-21 | 19:53:39 JST | Claude Code | 手順24: 文書・ノートブック・PDF・Go マイクロベンチ（新モジュールパスで再計測、docs/benchmark_go.txt）のコミットと push（4e217af） | ✅ ls-remote が HEAD と一致。誤り: コミット前の just lint が README のコード例の ruff format 違反で失敗していたのに、パイプの終了コードを見落としてコミットした → ruff format で直して 2a87679 を push、just lint / just test（124 passed）成功を確認 |
| 2026-12-21 | 19:54:01 JST | Claude Code | 手順25: gh api -X PATCH repos/yuki-inaho/intrinsic_image_fu_sandbox -f name=intrinsic_decomp_sandbox | ❌ プロキシが拒否: "Repository settings writes are not permitted through this proxy." (HTTP 403)。プラットフォームの拒否なので別経路は試さない。手順 25 は未完了のまま残し、利用者に GitHub の Settings → General → Repository name で intrinsic_decomp_sandbox に変えてもらう（停止条件）。コード側の名前（go.mod のモジュールパスを含む）は新しい名前で揃えてあり、改名後も旧 URL への push は GitHub の転送で届く。手順 26 は旧 URL での新しいクローン確認まで行う |
| 2026-12-21 | 19:54:46 JST | Claude Code | 手順26（一部）: 旧 URL で /tmp/fresh に新しくクローン → uv sync → just test、README の使用例を実行 | ✅ uv sync で libintrinsicdecomp.so を生成、Go テスト ok・pytest 124 passed。README の例が動く（auto → go-avx512、JieP relight 平均輝度 0.141、method_names 3 件）。新しい URL での clone と URL 表記の更新は、利用者が GitHub 上で改名した後に行う（手順 25 待ち）ため、手順 26 は未完了のまま |
| 2026-12-21 | 19:54:46 JST | Claude Code | 手順27: just test / just lint / git diff --check（作業ツリーと新しいクローンの両方） | ✅ 全成功（pytest 124 passed、Go 全 ok、ruff・gofmt・go vet 通過、diff --check 問題なし）。手順 25・26 は利用者の改名待ちで未完了のまま、手順 25 のエラー時対処（拒否されても作業は続ける）に従い先に進む |
| 2026-12-21 | 19:54:53 JST | Claude Code | 手順28: 成果判定（docs/lowlight_eval.json、docs/benchmark_methods.json、docs/benchmark.json、パリティ、0869030 の差分） | SC-1 達成（3 手法、例外テスト）。SC-2 達成（一致度は改名前と同一、go-avx2 0.331 s は 0.392 s の ±20% 以内）。SC-3 達成（STAR・JieP とも ≈1e-16）。SC-4 一部未達: JieP 達成（2.05/1.85）、STAR 未達（照明比 3.35 > 3.0、縞 1.93 は達成）。SC-5 達成（4.7×、4.9×）。SC-6 未達（GitHub の改名がプロキシに拒否され、利用者の操作待ち）。SC-7 達成（ノートブック §11–15、PDF 24 ページ）。SC-8 達成（手法ごとの変更は Go パッケージ＋登録行、Python モジュール＋登録。共有部品の一度きりの追加を明記） |
| 2026-12-21 | 19:54:53 JST | Claude Code | DoD 観点1 の照合 | ✅ 手順 28 の判定どおり |
| 2026-12-21 | 19:54:53 JST | Claude Code | DoD 観点2 の照合 | ✅ 手順 28 の判定どおり |
| 2026-12-21 | 19:54:53 JST | Claude Code | DoD 観点3 の照合 | ✅ 手順 28 の判定どおり |
| 2026-12-21 | 19:54:53 JST | Claude Code | DoD 観点4 の照合 | ✅ 手順 28 の判定どおり |
| 2026-12-21 | 19:54:53 JST | Claude Code | DoD 観点6 の照合 | ✅ 手順 28 の判定どおり |
| 2026-12-21 | 19:54:53 JST | Claude Code | DoD 観点8 の照合 | ✅ 手順 28 の判定どおり |
| 2026-12-21 | 19:54:53 JST | Claude Code | DoD 観点9 の照合 | ✅ 手順 28 の判定どおり |
| 2026-12-21 | 19:55:21 JST | Claude Code | DoD 観点11 の照合と §8 完了照合の記入 | ✅ 観点11 達成。未達: 観点5（STAR の照明比）、観点7・10（GitHub 改名待ち）。手順 25・26 は未完了 |
| 2026-12-21 | 19:55:21 JST | Claude Code | 手順29: §8 を記入し作業書をコミットして push | ✅ 下のコミットで push（ls-remote で確認） |
| 2026-12-21 | 20:24:38 JST | Claude Code | 手順25: 利用者が GitHub 上でリポジトリ名を intrinsic_decomp_sandbox に変更（2026-12-21 20:23 JST の返答）。add_repo で新しい名前を追加し、git remote set-url origin https://github.com/yuki-inaho/intrinsic_decomp_sandbox | ✅ gh api repos/yuki-inaho/intrinsic_decomp_sandbox → full_name yuki-inaho/intrinsic_decomp_sandbox。git ls-remote origin main = a19e0dc（ローカル HEAD と一致） |
| 2026-12-21 | 20:24:38 JST | Claude Code | 手順26: 新 URL で /home/claude/intrinsic_decomp_sandbox に clone（--depth 1）→ uv sync → just test。README・pyproject に旧 URL の記述がないことを確認（旧名は作業書の記録のみ） | ✅ clone の HEAD a19e0dc、uv sync で libintrinsicdecomp.so を生成、Go テスト ok・pytest 124 passed |
| 2026-12-21 | 20:24:38 JST | Claude Code | DoD 観点7・観点10 の照合、§8.8 追補 | ✅ 観点7（GitHub 上も新しい名前）、観点10（新しい名前の origin/main に分割 push の履歴、just test/lint 成功）を達成。未達は観点5 のみ |
| | | | | |

---

## 8. 完了照合・調査分析サマリ

### 8.1 調査メタ情報

- 照合日時: 2026-12-21 19:55 JST 頃、実行エージェント Claude Code（Claude Opus 5.5）
- 対象: `/home/claude/intrinsic_image_fu_sandbox`（`main`、照合時の HEAD は本節を含むコミットの直前が `2a87679`）
- 照合に使った証拠: 作業記録（§7）、`docs/lowlight_eval.json`、`docs/benchmark.json`、`docs/benchmark_methods.json`、`tests/test_backend_parity.py` の結果、`git show --stat 0869030`、`/tmp/fresh` の新しいクローンでの `uv sync && just test`

### 8.2 現況サマリ

- 3 手法（fu2019, star2020, jiep2017）が共通の `decompose(image, method, params=, backend=, workers=)` で動き、Go と NumPy の結果が一致する。
- 手法インターフェースとレジストリ（Go `method`、Python `core`/`registry`）、汎用 C API（`idc_*`）、共通数値部品（`imgops`/`ops.py`）、手法共通の低照度強調（`enhance.relight`）に作り直した。
- Python パッケージ・Go モジュール・共有ライブラリ・C API・ノートブック・PDF は新しい名前になった。**GitHub リポジトリの改名だけが、プロキシの拒否で未実施**（利用者の操作待ち）。

### 8.3 ゴール要求分析との照合

| ID | 内容 | 判定 | 証拠 |
| :--- | :--- | :--- | :--- |
| ER-1 | SOLID/KISS/DRY・再利用性・拡張性 | 達成 | `docs/architecture.md`、`go/method`、`core.py`、0869030 の差分 |
| ER-2 | 2 手法追加 | 達成（STAR・JieP） | `go/methods/*`、`methods/*.py`、テスト |
| ER-3 | リポジトリ名・モジュール名 | 一部（コード側は達成、GitHub 上の改名は未実施） | 08351fe、手順 25 の記録 |
| ER-4 | テスト・ノートブック・PDF・最適化比較・逐次 push | 達成 | §7 |
| IC-1 | Fu の回帰なし | 達成 | 手順 1・10 の一致度が同一 |
| IC-2 | 非ニューラル・ライセンス | 達成（公式コードは複製せず） | `docs/algorithm.md` |
| IC-3 | fallback なし | 達成 | `tests/test_api.py`、`tests/test_native.py` |

### 8.4 完了の定義との照合

- 観点1〜4, 6, 8, 9: 達成（§6 で [x]）。
- 観点5: **未達のまま残す**。JieP は照明比 2.05・縞 1.85 で達成、STAR は照明比 3.35 で基準 3.0 に届かない（縞 1.93 は達成）。基準は変えていない。
- 観点7: **未達**。GitHub の改名がプロキシに拒否された（"Repository settings writes are not permitted through this proxy." HTTP 403）。
- 観点10: `just test`・`just lint` は成功、push は 8 回（コミット 9 件、本節のコミットを含む）に分けた。「新しい名前の origin/main」は観点7 の改名後に満たされる（改名すると履歴はそのまま移る）ため、それまで未達として残す。
- 観点11: 本節で達成。

### 8.5 実行した確認コマンドと結果

| コマンド | 結果 |
| :--- | :--- |
| `just test` | Go 全 ok、pytest 124 passed |
| `just lint` / `git diff --check` | 通過 |
| `uv run python tmp/parity.py` | Fu の 6 バックエンドの一致度が改名前と同一 |
| `just eval-lowlight` | §8.4 の数値 |
| `just bench` | fu2019 go-avx2 0.331 s、STAR 4.7×、JieP 4.9× |
| `/tmp/fresh` で `uv sync && just test` | 124 passed |

### 8.6 未達・未確認項目とリスク

- STAR の照明比が目標に届かない。論文どおり重みを 2 乗した結果、暗い画像で照明が平らになりすぎる。重みを 2 乗しない版は試作で照明の変化が大きくなった（`tmp/proto_star_var.py`）が、論文からの逸脱になるため採用していない。
- STAR と fu2019 は、`relight` で暗い画像があまり明るくならない（シェーディングの倍率が画像の明るさに結び付かないため）。倍率をそろえる処理を足すかは利用者の判断事項。
- JieP の形状重みは論文の式が読めず再構成した。公式コードとの数値比較はしていない（コードのページを取得できなかった）。
- GitHub の改名後、手順 26 の新 URL での clone 確認が残る。

### 8.7 最終判定

**未完了（2 点）**。DoD 観点7・観点10 は GitHub 上の改名（利用者の操作）待ち、観点5 は STAR が提案目標に届かなかった実測結果として未達のまま残す。それ以外の作業はすべて完了し push 済み。
再開条件: 利用者が GitHub の Settings → General → Repository name で `intrinsic_decomp_sandbox` に改名したら、`git remote set-url origin https://github.com/yuki-inaho/intrinsic_decomp_sandbox` と新 URL での clone・`just test` を行い、手順 25・26 と観点7・10 を閉じる。

### 8.8 追補（利用者の改名後の再照合、2026-12-21 20:25 JST 頃）

- 利用者が GitHub 上でリポジトリ名を `intrinsic_decomp_sandbox` に変更した。リモートを新 URL に切り替え、新 URL での clone・`uv sync`・`just test`（124 passed）を確認し、手順 25・26 と DoD 観点7・10 を閉じた。
- 残る未達は DoD 観点5（STAR の照明比 3.35 が提案目標 3.0 に届かない）のみ。実測結果として未達のまま残す。
- 最終判定: 観点5 を除き完了。

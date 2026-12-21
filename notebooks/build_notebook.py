"""Build notebooks/intrinsic_decomp_demo.ipynb (unexecuted); run `just notebook` afterwards to execute it."""

import nbformat as nbf

cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


md(r"""
# 変分法の内在画像分解（Fu 2019・STAR 2020・JieP 2017）の Go＋Python 実装：動作確認ノート

パッケージ: `intrinsic_decomp`（このリポジトリ）。画像 $I$ を反射率 $R$ とシェーディング（照明）$S$ に $I\approx R\times S$ で分ける 3 手法を、同じ API で呼べる。

* `fu2019`: G. Fu, Q. Zhang, C. Xiao, *Towards High-Quality Intrinsic Images in the Wild*, ICME 2019（§1–10）
* `star2020`: J. Xu et al., *STAR: A Structure and Texture Aware Retinex Model*, IEEE TIP 2020（§11–15）
* `jiep2017`: B. Cai et al., *A Joint Intrinsic-Extrinsic Prior Model for Retinex*, ICCV 2017（§11–15）

ソルバ本体は Go（fu2019 は AVX2 / AVX-512 カーネルを含む 6 バックエンド、STAR・JieP は並列 PCG の `go`）、`numpy` バックエンドは式どおりの参照実装。

このノートで確かめること（§1–10 は fu2019、§11–15 は 3 手法の比較）:

1. 論文の式と、この実装での読み方
2. 利用できるバックエンド
3. 正解付き合成画像での精度（ベースライン比較）
4. 白飛び（露出オーバーとクリップ、鏡面ハイライト）での挙動
5. フリーライセンスの自然画像
6. 収束の様子（論文 Fig. 4 相当）
7. アブレーション（論文 Table 1 相当）
8. 応用：低照度強調（論文 §4.3）
9. CPU 実行時間の比較
10. データセット調査と CGIntrinsics での例題
11. 手法の一覧と構成（手法を足す手順）
12. STAR と JieP の式と、この実装での読み方
13. 3 手法の分解の比較（合成画像・自然画像・CGIntrinsics）
14. 低照度強調の比較（縞テスト・暗くした自然画像）
15. 手法別の実行時間
""")

md(r"""
## 1. 論文の式と実装での読み方

入力 $I$（$[0,1]$ の RGB）を反射率 $R$（RGB）とシェーディング $S$（白色光を仮定した 1 チャンネル）に分ける。

$$\min_{R,S}\ \|I-R\times S\|_2^2+\lambda_r\|\nabla R\|_0+\lambda_s\|\nabla S\|_2^2+\lambda_a\|S-\bar S\|_2^2\quad \text{s.t. } I\le S$$

ADMM（補助変数 $G=\nabla R$、誤差変数 $X$）で次を反復する（$\mu^k=2\mu^{k-1}$）。

* **G**（Eq. 8–9）: $Y=\nabla R^{k-1}+X^{k-1}$。画素ごとに $\sum_{c,d}Y^2\le 1/\mu$ なら $G=0$、それ以外は $G=Y$（L0 のハード閾値）。
* **R**（Eq. 10–11）: $R=\mathcal F^{-1}\!\left[\dfrac{\mathcal F(I/(S+\sigma))+\lambda_r\mu\,\mathcal F(\nabla^\top(G-X))}{1+\lambda_r\mu\sum_d|\mathcal F(\nabla_d)|^2}\right]$
* **X**（Eq. 12）: $X\leftarrow X+\nabla R-G$
* **S**（Eq. 13–14）: $S=\mathcal F^{-1}\!\left[\dfrac{\mathcal F(\lambda_a\bar S+\mathrm{mean}_c\,I_c/(R_c+\sigma))}{1+\lambda_a+\lambda_s\sum_d|\mathcal F(\nabla_d)|^2}\right]$, その後 $S=\max(S,\max_c I_c)$

既定値は論文 §3.4 のとおり: $\lambda_r=0.001,\ \lambda_s=0.01,\ \lambda_a=0.06,\ \bar S=0.5,\ \mu^0=1,\ \epsilon_1=\epsilon_2=0.001,\ \sigma=10^{-4}$。

論文から読み取れない点・誤植と思われる点は次のように決めた（詳細は `docs/algorithm.md`）。

| 箇所 | 論文 | この実装 |
| :--- | :--- | :--- |
| Eq. 9 の $Y$ | $X-\nabla R$ | $\nabla R+X$（Eq. 8 の最小化解） |
| Eq. 11 の分母 | $R^{k-1}$ が掛かっている | 正規方程式どおり $1+\lambda_r\mu\sum|\mathcal F\nabla|^2$ |
| Eq. 14 の $I/R$ | 1 チャンネルの $S$ に RGB の比 | チャンネル平均 |
| $S^0$ | 記載なし | 全画素 1（$R^0=I$ と整合） |
| 反復上限 | なし | 100（到達したら `converged=False` を返す） |
| 勾配 | 記載なし | 周期境界の前進差分（FFT で対角化される） |

また $R$ 更新は、$\lambda_r\mu$ が $2^k$ で大きくなると float32 で平均（DC 成分）が壊れるため、
厳密に等価な形 $\mathrm{mean}(R)=\mathrm{mean}(f)$、$R-\mathrm{mean}=\mathcal F^{-1}[\mathcal F(f/c+d)/(1/c+L)]$（DC 除去）で計算する。
""")

code(r"""
import json, time, platform
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import intrinsic_decomp as ifu
from intrinsic_decomp import synthetic, baselines, metrics, images, enhance, _native
from skimage.transform import resize

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
plt.rcParams.update({"figure.dpi": 90, "axes.titlesize": 9, "font.size": 8})

def show_row(panels, titles, height=2.3):
    fig, axes = plt.subplots(1, len(panels), figsize=(2.3 * len(panels), height))
    for ax, p, t in zip(np.atleast_1d(axes), panels, titles):
        ax.imshow(np.clip(p, 0, 1), cmap=None if p.ndim == 3 else "gray", vmin=0, vmax=1)
        ax.set_title(t); ax.axis("off")
    fig.tight_layout(); plt.show()

def norm01(r):
    # reflectance is defined up to a global scale: show it divided by its 99th percentile
    return r / max(np.percentile(r, 99), 1e-6)
""")

md(r"""
## 2. 利用できるバックエンド

CPU が対応していないバックエンドを指定すると `BackendUnavailableError` になる（別のバックエンドへ黙って切り替えない）。
`backend="auto"` は AVX-512 → AVX2 → 汎用 float32 の順で使えるものを選び、選んだ名前を結果に返す。
""")

code(r"""
print("library", _native.version(), "| python", platform.python_version(), "| numpy", np.__version__)
for b in ifu.backends("fu2019"):
    reason = None if b == "numpy" else _native.backend_unavailable_reason("fu2019", b)
    print(f"{b:12s}", "available" if reason is None else f"unavailable: {reason}")
res = ifu.decompose(synthetic.make_scene(0, "patches", size=(64, 64)).image, backend="auto")
print("auto ->", res.backend, "| iterations", res.iterations, "| converged", res.converged)
""")

md(r"""
## 3. 正解付き合成画像

区分定数の反射率（ボロノイ状のパッチ／縞と文字状の模様）に、高さ場の Lambert 陰影（白色光）を掛けた画像。
評価条件は作業書 §2.4 で事前に固定した 12 シーン（seed 0–11、256×256）。指標はスケール不変 MSE（si-MSE、全体で 1 つのスケール）と LMSE。
比較対象は B1「一定シェーディング」（$S$=定数, $R=I/S$）と B2「輝度シェーディング」（$S=\max(\text{輝度},\max_c I)$）。
""")

code(r"""
rows = []
examples = {}
for seed in range(12):
    sc = synthetic.make_scene(seed, synthetic.KINDS[seed % 2])
    res = ifu.decompose(sc.image, backend="go-soa64")
    row = {"seed": seed, "kind": sc.kind, "iters": res.iterations}
    for name, (r, s) in {"ours": (res.reflectance, res.shading),
                         "B1": baselines.constant_shading(sc.image),
                         "B2": baselines.luminance_shading(sc.image)}.items():
        row[f"{name}_R"] = metrics.si_mse(sc.reflectance, r)
        row[f"{name}_S"] = metrics.si_mse(sc.shading, s)
    rows.append(row)
    if seed < 2:
        examples[seed] = (sc, res)

print("si-MSE        |      reflectance R      |        shading S")
print("seed kind  it  |   ours     B1     B2   |   ours     B1     B2")
for r in rows:
    print(f"{r['seed']:4d} {r['kind'][:5]:5s} {r['iters']:3d} | {r['ours_R']:.4f} {r['B1_R']:.4f} {r['B2_R']:.4f} |"
          f" {r['ours_S']:.4f} {r['B1_S']:.4f} {r['B2_S']:.4f}")
wins = sum(r["ours_R"] < min(r["B1_R"], r["B2_R"]) for r in rows)
print(f"\nscenes where ours beats both baselines on reflectance: {wins}/12")
print("median si-MSE R  ours %.5f  B1 %.5f  B2 %.5f" % tuple(np.median([r[k] for r in rows]) for k in ("ours_R", "B1_R", "B2_R")))
""")

code(r"""
for seed, (sc, res) in examples.items():
    b2r, b2s = baselines.luminance_shading(sc.image)
    show_row([sc.image, sc.reflectance, norm01(res.reflectance), norm01(b2r)],
             [f"input (seed {seed}, {sc.kind})", "GT reflectance", "ours reflectance", "B2 reflectance"])
    show_row([sc.shading, res.shading / res.shading.max(), b2s / b2s.max(), np.abs(res.reconstruction - sc.image).mean(axis=2) * 10],
             ["GT shading", "ours shading", "B2 shading", "|R·S − I| ×10"])
""")

md(r"""
**結果**: 本手法が B1・B2 の両方より反射率の si-MSE が小さかったのは 12 シーン中 7 シーン（中央値 0.0043、B1 0.0106、B2 0.0086）。
負けた 5 シーンのうち 4 つは輝度シェーディング B2 に負けており、縞と文字状の模様のシーン（seed 3, 7, 11）が多い。

図から読み取れる失敗の仕方は 2 つ。

* 陰影の暗い部分が反射率に残る（seed 0 の反射率の暗いしみ）。
* 反射率の模様がシェーディングにも写る。seed 1 では文字ラベルの枠と文字がシェーディングに出ている。
  また明るいパッチでは制約 $S=\max(S,\max_c I)$ が効いて $S$ が $\max_c I$ に張り付き、パッチの多角形の縁がシェーディングに残る
  （絶対スケール項が $S$ を $\bar S=0.5$ に引き寄せるため、明るい画素ほど制約に当たりやすい）。
""")

md(r"""
## 4. 白飛び（露出オーバー・クリップ、鏡面ハイライト）

同じシーンを露出倍率 1.0 / 1.5 / 2.0 / 3.0 で明るくして $[0,1]$ にクリップする。クリップされた画素では $I=R\times S$ が成り立たない。
さらに、白色の鏡面ハイライト（Blinn-Phong）を足した版も試す。
""")

code(r"""
sc = synthetic.make_scene(4, "patches")
panels_in, panels_r, panels_s, titles = [], [], [], []
for e in synthetic.EXPOSURES:
    img, frac = synthetic.overexpose(sc.image, e)
    res = ifu.decompose(img, backend="go-soa64")
    panels_in.append(img); panels_r.append(norm01(res.reflectance)); panels_s.append(res.shading)
    titles.append(f"x{e}  clipped {100 * frac:.0f}%  siMSE_R {metrics.si_mse(sc.reflectance, res.reflectance):.4f}")
show_row(panels_in, titles)
show_row(panels_r, ["reflectance"] * 4)
show_row(panels_s, ["shading"] * 4)
""")

code(r"""
ev = json.loads((ROOT / "docs" / "synthetic_eval.json").read_text())
exps = ev["conditions"]["exposures"]
fig, ax = plt.subplots(1, 2, figsize=(8, 2.8))
for key, label in (("ours", "ours"), ("B2_luminance", "B2 luminance")):
    med = [np.median([x[key]["si_mse_r"] for x in ev["overexposure"] if x["exposure"] == e]) for e in exps]
    ax[0].plot(exps, med, "o-", label=label)
ax[0].set_xlabel("exposure"); ax[0].set_ylabel("median si-MSE (reflectance)"); ax[0].legend()
clip = [np.median([x["clipped_fraction"] for x in ev["overexposure"] if x["exposure"] == e]) for e in exps]
ax[1].plot(exps, clip, "s-"); ax[1].set_xlabel("exposure"); ax[1].set_ylabel("median clipped fraction")
fig.suptitle("12 scenes, docs/synthetic_eval.json"); fig.tight_layout(); plt.show()
""")

code(r"""
sc = synthetic.make_scene(2, "patches")
img, frac = synthetic.add_highlights(sc, strength=1.0)
res = ifu.decompose(img, backend="go-soa64")
clipped = np.any(img >= 1.0, axis=2)
show_row([img, clipped.astype(float), norm01(res.reflectance), res.shading],
         [f"highlights ({100 * frac:.1f}% clipped)", "clipped mask", "reflectance", "shading"])
print("si-MSE R with highlights %.5f / shading max on clipped pixels %.3f"
      % (metrics.si_mse(sc.reflectance, res.reflectance), res.shading[clipped].max()))
""")

md(r"""
**観察**: 制約 $I\le S$ により、クリップされた画素（値 1）ではシェーディングが 1 に張り付き、そこでは陰影の情報が失われる。
露出が上がりクリップ率が増えるほど反射率の誤差は単調に悪化する（12 シーンの中央値で露出 1.0 → 3.0 で約 6 倍。露出 3.0 ではほぼ全画素がクリップ）。
露出 1.0（クリップなし）でも、明るいパッチの境界がシェーディングに多角形として現れている（§3 と同じ理由）。
鏡面ハイライトは反射率側にも白い斑点として残り、シェーディング側にも明るい斑点として出る。
論文のモデルはランバート面を仮定しているので、白飛びや鏡面反射は想定外の入力であり、前処理でマスクするなどの扱いが別に必要になる。
""")

md(r"""
## 5. フリーライセンスの自然画像

scikit-image に同梱されている CC0 / パブリックドメインの写真を使う（リポジトリには複製しない。出典は `data/SOURCES.md`）。
`rocket` は空と噴煙が白飛び気味の実例。
""")

code(r"""
for name, info in images.NATURAL_IMAGES.items():
    img = images.load(name)
    res = ifu.decompose(img, backend="auto")
    print(f"{name}: {img.shape[1]}x{img.shape[0]}, {info.license}, {info.author} | {res.backend} "
          f"{res.elapsed_s:.2f}s, {res.iterations} iterations, converged={res.converged}")
    show_row([img, norm01(res.reflectance), res.shading, np.abs(res.reconstruction - img).mean(axis=2) * 10],
             [name, "reflectance", "shading", "|R·S − I| ×10"], height=2.0)
""")

md(r"""
**観察**: カップや皿の色は反射率に、カップの内側の陰影はシェーディングに分かれる。
一方で、木目や猫の毛並みといった細かい明暗の模様はシェーディングにもはっきり写っている（論文 Fig. 3 が抑えると述べるテクスチャの写り込み）。
シェーディングは全体に $\bar S=0.5$ 付近に寄る。`rocket` では照明灯の光点がシェーディングに、白飛びした機体まわりで再構成誤差が大きい。
`astronaut` と `rocket` は収束までの反復が多い（52・61 回）。
""")

md(r"""
## 6. 収束の様子（論文 Fig. 4 相当）

反復 1・10・20 回で打ち切った結果と、相対変化 $\epsilon_R=\|R^k-R^{k-1}\|/\|R^{k-1}\|$, $\epsilon_S$ の推移。
""")

code(r"""
img = images.load("coffee")
snap = {k: ifu.decompose(img, params=ifu.Fu2019Params(max_iter=k, eps_r=0, eps_s=0), backend="auto") for k in (1, 10, 20)}
full = ifu.decompose(img, backend="auto")
show_row([norm01(snap[k].reflectance) for k in (1, 10, 20)] + [norm01(full.reflectance)],
         ["R, iteration 1", "R, iteration 10", "R, iteration 20", f"R, converged ({full.iterations})"], height=2.0)
show_row([snap[k].shading for k in (1, 10, 20)] + [full.shading],
         ["S, iteration 1", "S, iteration 10", "S, iteration 20", "S, converged"], height=2.0)
fig, ax = plt.subplots(figsize=(5, 2.6))
ax.semilogy(np.arange(1, full.iterations + 1), full.history["eps_r"], label="eps_R")
ax.semilogy(np.arange(1, full.iterations + 1), full.history["eps_s"], label="eps_S")
ax.axhline(1e-3, color="gray", ls="--", lw=0.8, label="tolerance 0.001")
ax.set_xlabel("iteration"); ax.legend(); fig.tight_layout(); plt.show()
""")

md(r"""
## 7. アブレーション（論文 Table 1 相当）

論文は IIW/SAW で評価しているが、ここでは正解付き合成データの si-MSE（反射率）で比べる（`docs/synthetic_eval.json`, 12 シーンの中央値）。
A1: $f_r$ なし（$\lambda_r=0$）、A2: L0→L1、A3: L0→L2、A4: $f_s$ なし（$\lambda_s=0$）、A5: $f_a$ なし（$\lambda_a=0$）。
""")

code(r"""
abl = ev["summary"]["ablation_median_si_mse_r"]
names = {"full": "full (L0)", "A1_no_fr": "A1 no f_r", "A2_l1": "A2 L1", "A3_l2": "A3 L2", "A4_no_fs": "A4 no f_s", "A5_no_fa": "A5 no f_a"}
for k, v in abl.items():
    print(f"{names[k]:12s} median si-MSE R = {v:.5f}")
sc = synthetic.make_scene(1, "stripes_text")
outs = {s: ifu.decompose(sc.image, params=ifu.Fu2019Params(sparsity=s), backend="go-soa64") for s in ("l0", "l1", "l2")}
show_row([sc.reflectance] + [norm01(outs[s].reflectance) for s in ("l0", "l1", "l2")],
         ["GT reflectance", "L0 (paper)", "L1", "L2"])
""")

md(r"""
この合成データでは $\lambda_a$（絶対スケール項）を外したときの悪化が最も大きく、L0 を L1 / L2 に替えた差は小さい。
論文 Table 1 の IIW/SAW での差ほどは開かない。合成データの反射率境界がはっきりしていて、どのノルムでも区分定数に近づきやすいためと考えられる（推測）。
""")

md(r"""
## 8. 応用：低照度強調（論文 §4.3）

暗くした画像（`synthetic.darken`: 0.25 倍してガンマ 1.5）を分解し、照明をガンマで圧縮して戻す。
論文 §4.3 の式は $I/S^{1/\gamma}=R\odot S^{1-1/\gamma}$ だが、§14 で 3 手法を同じ条件で比べるため、このパッケージでは全手法共通の
`enhance.relight`: $E=R\odot S^{1/\gamma}$（$\gamma=2.2$、JieP・STAR の強調手順）を使う。
""")

code(r"""
img = images.load("coffee")
dark = synthetic.darken(img)
res = ifu.decompose(dark, backend="auto")
res0 = ifu.decompose(dark, params=ifu.Fu2019Params(lambda_a=0.0), backend="auto")  # reference only: no absolute-scale term
bright, bright0 = enhance.relight(res), enhance.relight(res0)
show_row([dark, bright, bright0, img], ["dark input", "relit (paper defaults)", "relit, lambda_a = 0 (reference)", "original"])
print("mean brightness: dark %.3f | relit %.3f | lambda_a=0 %.3f | original %.3f" % (dark.mean(), bright.mean(), bright0.mean(), img.mean()))
print("median shading: paper defaults %.3f | lambda_a=0 %.3f" % (np.median(res.shading), np.median(res0.shading)))
""")

md(r"""
**観察**: 論文の既定パラメータでは明るさの上がり方が小さい（平均輝度 0.037 → 0.059）。
絶対スケール項が暗い画像でも $S$ を $\bar S=0.5$ 付近に保つ（中央値 0.378）ため、$S^{1/2.2}$ を掛け直しても全体はあまり明るくならない。
参考として $\lambda_a=0$（絶対スケール項なし）にすると $S$ の中央値が 0.134 に下がり、平均輝度は 0.104 まで上がるが、元画像（0.387）には遠い。
低照度補正には §14 の JieP のほうが向いている。
""")

md(r"""
## 9. CPU 実行時間の比較

`just bench` の結果（640×480、30 反復に固定、ウォームアップ 1 回＋5 回の中央値、4 ワーカー）。
各バックエンドが加える最適化は表の「what it adds」列のとおり。下のセルでは、その場で 256×256 の小さな計測もする。
""")

code(r"""
bj = json.loads((ROOT / "docs" / "benchmark.json").read_text())
base = next(r for r in bj["results"] if r["backend"] == "numpy")["median_s"]
print(bj["machine"]["cpu"], "|", bj["machine"]["cpu_count"], "CPUs |", ", ".join(bj["machine"]["simd_flags"]))
for r in bj["results"]:
    print(f"{r['backend']:12s} median {r['median_s']:.3f} s  ({1000 * r['median_s'] / r['iterations']:.1f} ms/iter)  x{base / r['median_s']:.2f} vs numpy")
for s in bj["scaling"]:
    print(f"scaling {s['backend']:12s} workers={s['workers']} median {s['median_s']:.3f} s")
fig, ax = plt.subplots(figsize=(6, 2.8))
ax.barh([r["backend"] for r in bj["results"]], [r["median_s"] for r in bj["results"]], color="#4C78A8")
ax.invert_yaxis(); ax.set_xscale("log"); ax.set_xlabel("seconds per decomposition (640x480, 30 iterations)")
fig.tight_layout(); plt.show()
""")

code(r"""
img = synthetic.make_scene(0, "patches", size=(256, 256)).image
p = ifu.Fu2019Params(max_iter=20, eps_r=0, eps_s=0)
for b in ifu.available_backends("fu2019"):
    ifu.decompose(img, params=p, backend=b)  # warm-up (plan construction, page faults)
    t = [ifu.decompose(img, params=p, backend=b).elapsed_s for _ in range(3)]
    print(f"{b:12s} {1000 * np.median(t):8.1f} ms  (256x256, 20 iterations, live)")
""")

md(r"""
最適化の内訳（`docs/benchmark_go.txt`、Go のマイクロベンチ）:

* **並列化**（go-naive → go-parallel）: 行・列 FFT と要素演算を goroutine に分割。
* **データ配置とアルゴリズム**（go-parallel → go-soa64）: 実部・虚部を別平面に置き（SoA）、列方向 FFT を「行全体を 1 本のベクトル」として一度に処理するバッチ Stockham FFT、転置、実画像 2 枚を 1 回の複素 FFT に詰める（実数ペア詰め込み）、全 FFT 段を 32 レーンずつ L2 キャッシュに載せたまま処理するキャッシュブロッキング。
* **float32 化**（go-soa64 → go-soa32）。
* **SIMD**（go-soa32 → go-avx2 / go-avx512）: radix-2/4 専用バタフライと汎用 radix-r カーネルを Go アセンブリで（AVX2+FMA は 8 レーン、AVX-512 は 16 レーン）。
  このマシン（4 vCPU の共有 VM）では AVX-512 は AVX2 より速くならなかった。データが L2 からの転送で律速しているためと考えられる。
""")

md(r"""
## 10. データセット調査と CGIntrinsics での例題

論文が使った IIW / SAW と、関連研究のデータセットのライセンスを調べた（詳細 `docs/datasets.md`）。

| データセット | ライセンス | 判断 |
| :--- | :--- | :--- |
| IIW (Bell et al. 2014) | 明示を確認できず（配布サイトの DNS も解決しない） | 使わない |
| SAW (Kovacs et al. 2017) | 明示を確認できず（同上） | 使わない |
| **CGIntrinsics (Li & Snavely 2018)** | **CC BY 4.0** | **数枚を例題に使用** |
| MIT Intrinsic Images (Grosse et al. 2009) | 明示なし | 使わない |
| MID Intrinsics (Careaga & Aksoy 2023) | CC BY-NC-SA 4.0（非商用） | 使わない |
| MAW (Wu et al. 2023) | 明示を確認できず | 使わない |

CGIntrinsics（約 32 GB の ZIP）から `scripts/fetch_dataset_samples.py` で HTTP Range を使い、4 枚だけを取得した（`data/cgintrinsics/`）。
選定規則は取得前に固定した: シーン名を辞書順に並べて等間隔に 4 シーン、各シーンで番号が最小の画像。正解反射率（albedo）とマスクが付いている。
帰属: Zhengqi Li and Noah Snavely, "CGIntrinsics: Better Intrinsic Image Decomposition through Physically-Based Rendering", ECCV 2018, CC BY 4.0。

保存値（8 bit）のまま使う。画像 / 正解反射率 の比のチャンネル間のばらつきが、sRGB を線形化した場合より小さかった（つまり保存値のままで $I\approx R\times S$ が成り立つ）ため。
比較用の「正解シェーディング」は、正解反射率が 0.05 以上の画素で $I/R$ のチャンネル平均とした。
""")

code(r"""
from intrinsic_decomp import datasets
samples = datasets.cgintrinsics_samples()
print("              |  si-MSE R            | LMSE R        | si-MSE S")
print("scene clip% it | ours   B1     B2     | ours   B2     | ours   B2")
for smp in samples:
    res = ifu.decompose(smp.image, backend="auto")
    b1r, _ = baselines.constant_shading(smp.image)
    b2r, b2s = baselines.luminance_shading(smp.image)
    valid = smp.mask & (smp.reflectance.min(axis=2) >= 0.05)
    gt_s = (smp.image / np.maximum(smp.reflectance, 1e-6)).mean(axis=2)
    clip = 100 * np.any(smp.image >= 0.999, axis=2).mean()
    r = lambda est: metrics.si_mse(smp.reflectance, est, smp.mask)
    s = lambda est: metrics.si_mse(gt_s, est, valid)
    print(f"{smp.scene[:6]} {clip:4.1f} {res.iterations:2d} | {r(res.reflectance):.4f} {r(b1r):.4f} {r(b2r):.4f} |"
          f" {metrics.lmse(smp.reflectance, res.reflectance):.4f} {metrics.lmse(smp.reflectance, b2r):.4f} |"
          f" {s(res.shading):.4f} {s(b2s):.4f}")
    show_row([smp.image, smp.reflectance, norm01(res.reflectance), norm01(b2r)],
             [f"{smp.scene[:6]}/{smp.frame}", "GT reflectance", "ours reflectance", "B2 reflectance"], height=2.0)
    show_row([np.where(valid, gt_s, 0) / max(np.percentile(gt_s[valid], 99), 1e-6), res.shading, b2s, np.abs(res.reconstruction - smp.image).mean(axis=2) * 10],
             ["GT shading (I/R, valid px)", "ours shading", "B2 shading", "|R·S − I| ×10"], height=2.0)
""")

md(r"""
**観察**: 反射率の si-MSE で本手法が B1・B2 の両方を上回ったのは 4 枚中 3 枚（006442, ad331e, ffe2cd）。55ccb5 では輝度シェーディング B2 のほうが良かった。
LMSE（局所誤差）では 4 枚中 3 枚で本手法が B2 より小さい。シェーディングの si-MSE は B2 と 2 勝 2 敗。

* 推定した反射率には照明のむら（部屋の奥の明暗、窓まわりの明るさ）がかなり残り、見た目は入力画像に近い。
* 天板の石目やガラス戸の模様がシェーディングに写る（合成データ・自然画像と同じテクスチャの写り込み）。
* このデータの正解反射率は窓（屋外）が黒で、マスクは全画素が有効になっている。窓の画素はどの手法でも大きな誤差になるので、上の数値はその分だけ全体に大きい。
* 4 枚とも 33–35 反復で収束した。画像の 0–5% の画素はクリップしており、§4 の白飛びの実例にもなっている。

4 枚だけの結果なので、手法の良し悪しを数値で言い切れる量ではない。
""")
md(r"""
## 11. 手法の一覧と構成

3 手法は同じ `intrinsic_decomp.decompose(image, method, params=..., backend=..., workers=...)` で呼べ、同じ形の結果（`Decomposition`）を返す。
手法の追加は「Go のパッケージ 1 つ＋登録 1 行」「Python のモジュール 1 つ＋登録 1 行」で済み、C API・`decompose`・低照度強調・評価スクリプトは変えない（`docs/architecture.md`）。
STAR と JieP はこの手順だけで追加した。
""")

code(r"""
for name in ifu.method_names():
    m = ifu.get_method(name)
    avail = ifu.available_backends(name)
    print(f"{name:9s} {m.summary}")
    print(f"{'':9s} params {m.params_type.__name__}, history {m.history_names}, backends {avail}")
print()
print(ifu.Star2020Params())
print(ifu.Jiep2017Params())
""")

md(r"""
## 12. STAR と JieP の式と、この実装での読み方

どちらも RGB を HSV に変え、明度 $O=V=\max_c I$ を照明 $L$ と反射率 $R_v$ に分ける。RGB の反射率は $R=I\odot R_v/(V+\sigma)$（色相と彩度を保つ）、シェーディングは $S=L$。

**STAR**（Eq. 9, 10, 13, 16）:
$$\min_{L,R}\ \|O-L\odot R\|^2+\alpha\|S_0\odot\nabla L\|^2+\beta\|T_0\odot\nabla R\|^2,\quad
S_0=\frac{1}{|\mathrm{box}_3(\nabla L)|^{\gamma_s}+\varepsilon_w},\ T_0=\frac{1}{|\mathrm{box}_3(\nabla R)|^{\gamma_t}+\varepsilon_w}$$
$\gamma_s=1.5>1$ で大きな構造を照明に、$\gamma_t=0.5<1$ で細かい質感を反射率に回す。$L_0=R_0=O^{0.5}$、重み地図を 4 回作り直し、その間に最大 20 回の交互更新（$L$ と $R$ の相対変化のどちらかが 0.01 以下で打ち切り）。
$\alpha=0.001,\ \beta=0.0001$。

**JieP**（Eq. 1–3, 12, 13）:
$$E=\|L\odot R-O\|^2+\alpha\sum_d\sum\frac{|\nabla_d L|}{|\mathrm{box}_3(\nabla_d L)|+\varepsilon_w}+\beta\|\nabla R\|_1+\lambda\|L-B\|^2,\quad B=\max_{3\times3}V$$
形状事前（局所変動の偏差）は構造では 1、質感では大きくなるので、照明に質感が入るのを抑える。明チャンネル $B$ が照明の大きさを決める。
IRLS で重み付き 2 次形式にし、$L_0=O$、$R_0=1$、最大 20 回。$\alpha=0.001,\ \beta=0.0001,\ \lambda=0.25$。

どちらも線形方程式 $(\mathrm{diag}(a)+\sum_d D_d^\top W_d D_d)x=b$ を Jacobi 前処理付き共役勾配法で解く（Go は行単位の並列化、ワーカー数で結果は変わらない）。

| 点 | 論文 | この実装 |
| :--- | :--- | :--- |
| 重みの分母の小定数 $\varepsilon_w$ | 値の記載なし | 0.01 |
| JieP の形状重み | 読めた版では式が崩れていた | $u_d=1/((|\nabla_d L|+\varepsilon_w)(|\mathrm{box}_3\nabla_d L|+\varepsilon_w))$（式 2 の比の IRLS として再構成） |
| 境界 | 記載なし | Neumann（端の差分は 0） |
| 公式コード | MATLAB | 複製していない（ライセンスを確認できなかったため、論文の式から実装） |
""")

md(r"""
## 13. 3 手法の分解の比較

まず §3 の正解付き合成 12 シーン（反射率・シェーディングの si-MSE の中央値、`docs/lowlight_eval.json`）。STAR と JieP は低照度補正のための手法なので、ここでは基準を設けず測るだけにした。
""")

code(r"""
le = json.loads((ROOT / "docs" / "lowlight_eval.json").read_text())
print("median over 12 scenes | si-MSE R | si-MSE S")
for k, v in le["synthetic"]["median"].items():
    print(f"{k:21s} | {v['si_mse_r']:.5f}  | {v['si_mse_s']:.5f}")
sc = synthetic.make_scene(0, "patches")
outs = {m: ifu.decompose(sc.image, m, backend="auto") for m in ifu.method_names()}
show_row([sc.reflectance] + [norm01(outs[m].reflectance) for m in outs], ["GT reflectance"] + [f"{m} R" for m in outs])
show_row([sc.shading] + [outs[m].shading / outs[m].shading.max() for m in outs], ["GT shading"] + [f"{m} S" for m in outs])
""")

md(r"""
自然画像（CC0）とCGIntrinsics の 1 枚（正解反射率つき）。シェーディングは各手法とも最大値で正規化して表示する。
""")

code(r"""
from intrinsic_decomp import datasets
cases = [("coffee", images.load("coffee"), None)]
smp = datasets.cgintrinsics_samples()[2]
cases.append((f"CGI {smp.scene[:6]}", smp.image, smp.reflectance))
for title, img, gt in cases:
    outs = {m: ifu.decompose(img, m, backend="auto") for m in ifu.method_names()}
    show_row([img] + [norm01(outs[m].reflectance) for m in outs], [title] + [f"{m} R" for m in outs], height=2.0)
    show_row(([gt] if gt is not None else [img]) + [outs[m].shading / outs[m].shading.max() for m in outs],
             (["GT reflectance"] if gt is not None else ["input"]) + [f"{m} S" for m in outs], height=2.0)
print("CGIntrinsics si-MSE R (docs/lowlight_eval.json):")
for row in le["cgintrinsics"]["samples"]:
    print(f"  {row['scene'][:6]}  " + "  ".join(f"{m} {row[m]:.4f}" for m in ifu.method_names()))
""")

md(r"""
**観察**:

* 合成 12 シーンでは STAR の反射率 si-MSE の中央値（0.0040）が fu2019（0.0043）とほぼ同じで最も小さく、JieP（0.0084）は輝度シェーディングのベースライン B2（0.0086）と同程度。
* STAR のシェーディングは非常に滑らかで、合成データの正解シェーディングに見た目が最も近い。その分、物体の形による陰影（カップの丸み、CGIntrinsics の家具の陰）まで均してしまい、自然画像ではぼけた明暗の塊になる。
* JieP のシェーディングは明チャンネル $B=\max_{3\times3}V$ に引き寄せられるので、物体の輪郭や明るい物体の形がそのまま入る。反射率はその分平らになり、色が強く出る（合成データの反射率が実際より鮮やか）。正解との誤差は大きいが、§14 の強調では模様と色が残る方向に働く。
* fu2019 のシェーディングは反射率の境界（パッチの多角形、木目）が写る。
* CGIntrinsics の 4 枚の反射率 si-MSE は、3 枚で STAR か fu2019 が最小、1 枚（55ccb5）で JieP が最小。4 枚では手法の優劣は言い切れない。
""")

md(r"""
## 14. 低照度強調の比較

**縞テスト**（作業書 §2.2 で事前に固定）: 照明が左 0.05 → 右 0.4（8 倍）に変わる中に、幅 2 画素の縦縞（反射率 0.45 / 0.9、2 倍）がある灰色画像。
各手法で分解して `enhance.relight`（$E=R\odot S^{1/2.2}$）で戻し、
「照明比」（右 1/4 列と左 1/4 列の平均の比。入力 4.79、完全な分解なら大域ガンマと同じ 2.04）と
「暗部の縞コントラスト」（左 1/4 列で明縞÷暗縞。入力 2.03、完全な分解なら 2.01、大域ガンマ `enhance.global_gamma` では 1.38）を測る。
目標（提案目標）は STAR・JieP がそれぞれ照明比 ≤ 3.0 かつ縞コントラスト ≥ 1.6。
""")

code(r"""
img = synthetic.lowlight_stripes()
rows = {"input": img, "global_gamma": enhance.global_gamma(img)}
for m in ifu.method_names():
    rows[m] = enhance.relight(ifu.decompose(img, m, backend="auto"))
print("                 illumination ratio   stripe contrast (dark side)")
for k, e in rows.items():
    ill, st = metrics.lowlight_stripe_metrics(e)
    print(f"{k:16s} {ill:10.2f}            {st:10.2f}")
print("meets target:", le["stripes"]["meets_target"])
fig, ax = plt.subplots(figsize=(7, 2.6))
for k, e in rows.items():
    ax.plot(e.mean(axis=2)[0, :64], label=k, lw=1)
ax.set_xlabel("column (left quarter: darkest part)"); ax.set_ylabel("value"); ax.legend(fontsize=7, ncol=3); fig.tight_layout(); plt.show()
show_row([rows[k][:, :128] for k in rows], list(rows), height=1.6)
""")

md(r"""
**暗くした自然画像**（CC0／パブリックドメイン 4 枚と CGIntrinsics 1 枚を `synthetic.darken` で暗くしたもの）。左から入力、大域ガンマ、3 手法の `relight`、元画像。
""")

code(r"""
darks = [(name, images.load(name)) for name in images.NATURAL_IMAGES] + [(f"CGI {smp.scene[:6]}", smp.image)]
for name, img in darks:
    dark = synthetic.darken(img)
    outs = [enhance.relight(ifu.decompose(dark, m, backend="auto")) for m in ifu.method_names()]
    show_row([dark, enhance.global_gamma(dark)] + outs + [img],
             [f"{name} (dark)", "global gamma"] + list(ifu.method_names()) + ["original"], height=1.9)
    print(name, "mean brightness | dark %.3f | gamma %.3f | " % (dark.mean(), enhance.global_gamma(dark).mean())
          + " | ".join(f"{m} {o.mean():.3f}" for m, o in zip(ifu.method_names(), outs)) + " | original %.3f" % img.mean())
""")

md(r"""
**観察**:

* **縞テスト**: JieP は照明比 2.05（理想 2.04）まで照明むらを縮め、暗部の縞コントラストも 1.85 と入力（2.03）に近く保った。目標（照明比 ≤ 3.0、縞 ≥ 1.6）を満たす。
  STAR は縞を最もよく保つ（1.93）が、照明比が 3.35 で目標に届かない。照明が滑らかすぎて、8 倍の照明の傾きの一部が反射率側に残るため。
  fu2019 は縞も照明比も大域ガンマより悪い。対照の大域ガンマは照明比は理想どおりだが、縞コントラストが 1.38 まで落ちる（模様も一緒に圧縮される）。
* **暗くした自然画像**: 平均輝度は大域ガンマが最も明るく（coffee 0.188）、次が JieP（0.141）。JieP は大域ガンマより色が濃く、白っぽく褪せない（皿の赤、猫の毛並み、宇宙飛行士の服の色）。
  STAR（0.072）と fu2019（0.059）はあまり明るくならない。両者ともシェーディングの大きさが画像の明るさに結び付いていない（fu2019 は $\bar S$ に引き寄せられ、STAR は $L$ と $R$ の間で全体の倍率が決まらず $L_0=O^{0.5}$ 付近に残る）ため、$E=R\odot S^{1/2.2}$ がほぼ一定の倍率にしかならない。
  STAR を低照度補正に使うなら、強調の前に $L$ の倍率をそろえる（例えば $\max R_v=1$ になるように $L$ を割り戻す）処理が別に要る。今回は評価条件を事前に固定したため、その処理は加えていない。
* 今回の 3 手法はノイズを別成分として分けない。暗部のノイズまで扱う手法（貼り付けメモの STGV-AIC など）は今回の対象外とした。
""")

md(r"""
## 15. 手法別の実行時間

`just bench`（`benchmarks/bench_methods.py`）の結果。640×480 に縮小・暗くした coffee、各手法の既定パラメータ（各自の停止則で止まる）、
NumPy 参照、Go 1 ワーカー、Go 4 ワーカーの 3 回の中央値。提案目標は STAR・JieP で Go 4 ワーカーが NumPy の 3 倍以上速いこと。
""")

code(r"""
bm = json.loads((ROOT / "docs" / "benchmark_methods.json").read_text())
print(bm["machine"]["cpu"], "|", bm["conditions"]["height"], "x", bm["conditions"]["width"])
for r in bm["results"]:
    print(f"{r['method']:9s} {r['backend']:10s} workers {r['workers']}  iterations {r['iterations']:3d}  "
          f"{r['median_s']:7.3f} s  x{r['speedup_vs_numpy']:.1f} vs numpy")
print("meets target (>= 3x):", bm["meets_target"])
fig, ax = plt.subplots(figsize=(6.5, 2.8))
labels = [f"{r['method']} {r['backend']} w{r['workers']}" for r in bm["results"]]
ax.barh(labels, [r["median_s"] for r in bm["results"]], color="#4C78A8")
ax.invert_yaxis(); ax.set_xscale("log"); ax.set_xlabel("seconds per decomposition (640x480)")
fig.tight_layout(); plt.show()
""")

md(r"""
**観察**: 640×480 で、Go 4 ワーカーは NumPy 参照に対して STAR 4.7 倍（20.95 s → 4.43 s）、JieP 4.9 倍（7.76 s → 1.58 s）で、目標（3 倍以上）を満たした。
Go 1 ワーカーでは約 2 倍で、残りは行単位の並列化による（NumPy 側も内積に BLAS の複数スレッドを使っていた）。
STAR が遅いのは、重みの 2 乗で線形方程式の条件が悪くなり、PCG の反復が多くなるため。
fu2019 は FFT で解けるので、収束まで 59 反復しても 0.68 秒で最も速い。
""")
nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["title"] = "変分法の内在画像分解（Fu 2019・STAR 2020・JieP 2017）の Go＋Python 実装：動作確認ノート"
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb["metadata"]["language_info"] = {"name": "python"}
nbf.write(nb, "notebooks/intrinsic_decomp_demo.ipynb")
print("cells:", len(cells))

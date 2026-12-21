# Intrinsic-image datasets: licences and availability

Surveyed on 2026-12-21 for picking a few freely usable example images. "Reachable" refers
to this work environment, whose outbound network goes through an allow-list proxy.

| Dataset | Content | Licence (where it is stated) | Reachable here | Decision |
| :--- | :--- | :--- | :--- | :--- |
| IIW, Bell, Bala, Snavely (SIGGRAPH 2014) — used by the paper (WHDR) | 5,230 real photos (OpenSurfaces / Flickr) with pairwise reflectance judgements | no dataset-wide licence found in the pages that could be read; photos come from Flickr under individual licences | no: `opensurfaces.cs.cornell.edu` and `intrinsic.cs.cornell.edu` did not resolve | not used |
| SAW, Kovacs et al. (CVPR 2017) — used by the paper (AP) | shading annotations | not found | no (same hosts) | not used |
| CGIntrinsics, Li & Snavely (ECCV 2018) | rendered images with ground-truth reflectance | **CC BY 4.0** (https://research.cs.cornell.edu/cgintrinsics) | no: `www.cs.cornell.edu` refused by the proxy (HTTP 403) | **candidate**: `scripts/fetch_dataset_samples.py` / `just fetch-dataset` fetch a few members by HTTP Range once the host is reachable |
| MIT Intrinsic Images, Grosse et al. (ICCV 2009) | 20 objects with ground truth | none stated (https://www.cs.toronto.edu/~rgrosse/intrinsic) | not tried | not used (licence unknown) |
| MID Intrinsics, Careaga & Aksoy (2023) | reflectance for the MIT Multi-Illumination dataset | CC BY-NC-SA 4.0 (https://github.com/compphoto/MIDIntrinsics) | not tried | not used (non-commercial) |
| MAW, Wu et al. (2023) | 888 images with measured albedo | not stated in the paper (https://arxiv.org/abs/2306.15662) | not tried | not used |
| Fu, Zhang, Xiao (ICME 2019) | — | the paper releases no dataset | — | — |

What was used instead: synthetic ground-truth scenes (`intrinsic_fu.synthetic`) and CC0 /
public-domain photographs shipped with scikit-image (`data/SOURCES.md`).

To add CGIntrinsics examples from a machine that can reach `www.cs.cornell.edu`:

    uv run python scripts/fetch_dataset_samples.py --list | head -50     # see the member names
    just fetch-dataset '<regex for a few image/albedo pairs>' 8           # writes tmp/cgintrinsics_samples + ATTRIBUTION.txt

# Intrinsic-image datasets: licences and availability

Surveyed on 2026-12-21 for picking a few freely usable example images. "Reachable" refers
to this work environment, whose outbound network goes through an allow-list proxy.

| Dataset | Content | Licence (where it is stated) | Reachable here | Decision |
| :--- | :--- | :--- | :--- | :--- |
| IIW, Bell, Bala, Snavely (SIGGRAPH 2014) — used by the paper (WHDR) | 5,230 real photos (OpenSurfaces / Flickr) with pairwise reflectance judgements | no dataset-wide licence found in the pages that could be read; photos come from Flickr under individual licences | no: `opensurfaces.cs.cornell.edu` and `intrinsic.cs.cornell.edu` did not resolve | not used |
| SAW, Kovacs et al. (CVPR 2017) — used by the paper (AP) | shading annotations | not found | no (same hosts) | not used |
| CGIntrinsics, Li & Snavely (ECCV 2018) | rendered images with ground-truth reflectance | **CC BY 4.0** (https://research.cs.cornell.edu/cgintrinsics) | yes, after the host was allowed on 2026-12-21 (first refused with HTTP 403) | **used**: 4 image / albedo / mask triples in `data/cgintrinsics/` |
| MIT Intrinsic Images, Grosse et al. (ICCV 2009) | 20 objects with ground truth | none stated (https://www.cs.toronto.edu/~rgrosse/intrinsic) | not tried | not used (licence unknown) |
| MID Intrinsics, Careaga & Aksoy (2023) | reflectance for the MIT Multi-Illumination dataset | CC BY-NC-SA 4.0 (https://github.com/compphoto/MIDIntrinsics) | not tried | not used (non-commercial) |
| MAW, Wu et al. (2023) | 888 images with measured albedo | not stated in the paper (https://arxiv.org/abs/2306.15662) | not tried | not used |
| Fu, Zhang, Xiao (ICME 2019) | — | the paper releases no dataset | — | — |

## CGIntrinsics examples

The archive `intrinsics_final.zip` is 32,489,572,911 bytes (84,773 entries, 1,855 scenes, 20,160
images). Only the central directory and 12 members (about 6.7 MB) were transferred with HTTP
Range requests by `scripts/fetch_dataset_samples.py`. Selection rule, fixed before fetching:
sort the scene directories that contain `images/<scene>/<id>_mlt.png` by name, take the scenes at
indices round(i·(N−1)/3), i = 0..3, and in each the image with the smallest id, plus its
`_mlt_albedo.png` and `_mlt_mask.png`:

| scene | frame |
| :--- | :--- |
| 006442794ad11eacab5b994920158cb9 | 000000 |
| 55ccb56de6be34848313815bf68dc9c1 | 000001 |
| ad331eb004fbfd342e1edae554b0e35f | 000000 |
| ffe2cde5c3f07e839eee174e73a4f888 | 000004 |

The files are unmodified and redistributed under CC BY 4.0 with `data/cgintrinsics/ATTRIBUTION.txt`.
They are loaded by `intrinsic_decomp.datasets.cgintrinsics_samples()` and evaluated in section 10 of
the notebook. The stored 8-bit values are used as they are, because the ratio image / albedo is
closer to grey (smaller spread across channels) in that encoding than after sRGB linearisation.

Also used: synthetic ground-truth scenes (`intrinsic_decomp.synthetic`) and CC0 /
public-domain photographs shipped with scikit-image (`data/SOURCES.md`).

To fetch more CGIntrinsics members:

    uv run python scripts/fetch_dataset_samples.py --list | head -50     # see the member names
    just fetch-dataset '<regex for a few image/albedo pairs>' 8           # writes tmp/cgintrinsics_samples + ATTRIBUTION.txt

# How this fork differs from the original CLAIM code

**Original:** [Tompson11/claim](https://github.com/Tompson11/claim), commit `d1c811b` (2025-12-17), the
code of *CLAIM: Camera-LiDAR Alignment with Intensity and Monodepth* (Zhang et al., IROS 2025).
**Fork:** [vape-metric/claim](https://github.com/vape-metric/claim), branch `main`. `git diff d1c811b`
shows every change.

The fork serves as a baseline in the comparison of the VAPE project, where CLAIM's loss (8), the
loss the default pipeline's random searches minimise, scores a LiDAR cloud seen by a camera at a
given pose. The method is unchanged: the loss, its weights, its patch sizes and its validity rules
are the released code's. The changes make the released code mathematically correct where it was
not, make it build with CUDA 13, and add a scorer of the loss and its tests.

Every correction below was checked numerically against an independent reference: on ten frames of
the ONCE dataset (1920 × 1020 images, 62 000 to 207 000 points), at several poses each, and on the
repository's KITTI and Waymo examples. `backend/test_images.py`, `backend/test_losses.py` and
`backend/test_score_frame.py` keep the properties as tests.

## 1. Corrections of the released code

### 1.1 Shared pixels: a race in the LiDAR images
`backend/src/loss_calculation.cu`, `lidar_depth_kernel`, `lidar_intensity_kernel`.

- **Released:** one GPU thread per point writes the point's inverse depth (or intensity) into its pixel
  without synchronisation. Where several points fall into one pixel, the pixel keeps whichever write
  lands last, which the GPU does not order. The same input gave 2 to 30 different images in 30 calls
  on every ONCE frame tested, and the depth and intensity images could keep different points in the
  same pixel. The loss was therefore not a function of the pose.
- **Fix:** a winner pass (`lidar_winner_kernel`, `atomicMax` of the point index per pixel) before the
  write: every pixel keeps the point with the highest index, which is what a loop over the points in
  their order leaves. The winner image is also exposed as `generate_lidar_winner`. The paper does not
  say which point a shared pixel shows; this rule is the deterministic form of what the released
  kernel usually did, not the only defensible one (a depth test keeping the nearest point would add
  occlusion handling the method does not have). Shared pixels are rare in a single scan (0.1 to 0.4 %
  of the drawn pixels of a ONCE frame) and common in clouds accumulated from several scans (3 to 68 %).
- **Verified:** equal to such a sequential loop on every pixel, on synthetic stress inputs (more
  points than pixels, coordinates on pixel corners, NaN and infinite coordinates, depths at the near
  limit ± 1 ulp, batches of three poses) and on the ten ONCE frames; identical across calls and
  across processes. The released kernel kept the highest-index point in 89 to 100 % of cases.

### 1.2 Pixel index: truncation toward zero
Same kernels.

- **Released:** `int u = uvd[0]` truncates toward zero, so points with `u` or `v` in (−1, 0) were drawn
  into the first column or row (and NaN coordinates, which the cast turns into 0, too).
- **Fix:** `floorf` with a floating-point range test: a point lies in pixel `(⌊u⌋, ⌊v⌋)`, the code's own
  convention (pixel `j` covers `[j, j + 1)`), and NaN coordinates are not drawn.
- **Verified:** on the ten ONCE frames 98 of 1.18 million points left the image, all with `u` in
  (−1, 0); no other point changed pixel.

### 1.3 Patch correlation in float32
`depth_sim_loss_kernel`.

- **Released:** the Pearson correlation of LiDAR inverse depth and monodepth in a patch was computed from
  float32 sums in the one-pass form `(n·Σxy − Σx·Σy) / √(n·Σx² − (Σx)²) / √(n·Σy² − (Σy)²)`, which cancels
  catastrophically when the values vary little around their mean (far, flat patches). 3.0 % of the
  valid patches were off by more than 10⁻³, up to 0.44: a patch whose `1 − ρ` is 0.436 reported `ρ > 1`.
- **Fix:** the same sums accumulated in double precision.
- **Verified:** every patch within one float32 ulp of a float64 two-pass Pearson (117 560 patches,
  40- and 80-pixel patches, both patch grids).

### 1.4 A perfectly correlated patch dropped as invalid
`depth_sim_loss_kernel`.

- **Released:** the kernel writes 0 for a patch without a valid correlation, and `pearson_loss` drops every
  0 from the mean. A valid patch with `ρ = 1` wrote `1 − 1 = 0` and was dropped too; the code guarded
  only `ρ > 1` (written as `1e-4`).
- **Fix:** `ρ ≥ 1` writes `1e-4`.
- **Verified:** on twelve exactly linear patches the released kernel dropped eight; the fixed one keeps
  all with a loss of at most `1e-4`. It never occurred on the ONCE frames.

### 1.5 Centroid test half a pixel off centre
`depth_sim_loss_kernel`.

- **Released:** a patch is valid only if its drawn pixels lie around its centre: their mean offset in `u` and
  `v` must not exceed a quarter of the patch. The offsets of the pixel indices `u₀ … u₀ + S − 1` were
  measured from `u₀ + S/2`, half a pixel right of (and below) their centre `u₀ + (S − 1)/2`, so a patch
  and its mirror image could pass and fail the test: drawn pixels centred 9.75 px left of the centre of
  a 40-pixel patch failed where 9.75 px right passed.
- **Fix:** the offsets are measured from `(u₀ + u₁ − 1)/2`, the centre of the patch's pixel indices.
  Of all the corrections this is the one that changes a heuristic the paper does not state; the test
  itself, its 15 pixels and its quarter-patch limit are the released code's.
- **Verified:** mirror images get one verdict. On the ten ONCE frames (four poses each, both patch sizes
  and grids) the verdicts equal a reference of the symmetric rule on all 117 560 patches; 287 changed,
  every one with its centroid in the half-pixel band (0 to 5 patches a grid on single scans, up to 12 on
  accumulated frames with 40-pixel patches), and the structure term of a patch grid moved by up to
  8·10⁻³ (median 6·10⁻⁴).

### 1.6 Entropies of the texture term
`backend/utils/loss_utils.py`, `NID_loss`.

- **Released:** the entropies of the normalised information distance `NID = 1 − MI / H(X, Y)` were
  `−Σ p log(p + 10⁻⁶)`, which biases every occupied bin: NID was off by up to 4.4·10⁻⁵ and exceeded 1
  where it equals 1.
- **Fix:** exact entropies, `−Σ xlogy(p, p)` (0 log 0 = 0). Where every LiDAR pixel falls into one joint
  bin, `H(X, Y) = 0` and NID is undefined: the released form returned −0.0, the best possible score, the
  exact form would return NaN; it scores 1, as the released code scores an undefined patch correlation.
- **Verified:** within 1.5·10⁻⁷ of a float64 NID; on the frames tested the ranking of poses along a
  trajectory is unchanged.

### 1.7 Equal intensities equalised to different values
`backend/dataset/private_dataset.py`, now `backend/utils/intensity_utils.py`.

- **Released:** the rank equalisation of the point intensities, taken from DVL (the point of rank `i`
  among `N` takes `⌊256·i/N⌋/256`), ranked equal intensities by their position in the array (Python's
  stable sort), so equal intensities took different values. DVL's own code splits ties as well, in
  whatever order `std::sort` leaves them. Quantised intensities are full of ties: on ONCE at least 99.9 %
  of the points share their intensity with others (121 to 215 distinct values per frame); the
  repository's KITTI example has 99 values. In a cloud made of two halves, the second half's points took 7 to 17 of 256 levels
  more than the first half's of equal intensity, and 32 % of the points changed bin of the 16-bin NID
  histogram.
- **Fix:** tied points share the value of their mid-rank (the average of the ranks they occupy); a point
  of unique intensity keeps its value. The tie rule is the fork's own and departs from CLAIM and DVL
  alike: it makes the equalised value a function of the intensity, where ranking ties by position
  became, in a cloud made of two halves, a systematic shift between the halves.
- **Verified:** equal to `scipy.stats.rankdata(method="average")`; points of unique intensity equal the
  released loop's values bit for bit.

### 1.8 Intrinsics read from four numbers; distortion coefficients
`backend/dataset/private_dataset.py`.

- **Released:** given `K` as `[fx, fy, cx, cy]`, the reader built the third row `[0, 0, cx]` instead of
  `[0, 0, 1]`. Projection reads only the first two rows, but undistortion (non-zero `D`) inverts the whole
  matrix: its maps were off by up to 10¹⁷ px. The coefficients also reached OpenCV as a Python list, which
  OpenCV 5 rejects.
- **Fix:** third row `[0, 0, 1]`; the coefficients passed as a float64 array.
- **Verified:** the undistorted image equals OpenCV's with the correct `K`. No shipped config has a
  non-zero `D`.

## 2. Kept as released

- The loss: two structure terms (patch grids offset by 0 and `S/2`), each divided by 5 (`λ₁ = 0.2`), plus
  NID (`λ₂ = 1`); 15 drawn pixels per valid patch; 16 bins per variable; inverse depth against Depth
  Anything V2's output.
- Behaviour the paper does not state: patches the monodepth leaves at zero (sky) without a valid
  correlation count as zero-loss patches in the mean; the centroid test itself; an undefined
  correlation scores 1; the default pipeline's grid search uses the two structure terms only.
- Depth Anything V2's own inference (resized to 518 px, upsampled with `align_corners=True`), which
  places the monodepth up to ±0.49 px off the image grid at its edges.
- Unchanged and noted: a hand-made input with NaN depth but finite pixel coordinates is still drawn
  (`z < 0.02` is false for NaN); points projected by `batch_project_points_to_image` cannot produce it,
  since a NaN depth makes `u` and `v` NaN. `depth_sim_loss2` (the order loss, unused) keeps the `ρ = 1`
  collision of 1.4. `api/calibrate_online.py` (the web interface) keeps the released equalisation loop.

## 3. Additions

- `backend/score_frame.py`: `load_monodepth()` loads Depth Anything V2 as the pipeline does, for the
  caller to hold; `FrameScorer(monodepth, image, K, pose, patch_size)` reads an image's monodepth and
  equalised grey once and returns, for any cloud and its intensities (numpy arrays), the loss the
  default pipeline's random searches give a candidate pose (`pearson_loss / 5` for both grids plus
  `NID_loss`, in that order), bit for bit for one pose (checked on the KITTI and Waymo examples; inside
  a 216-pose batch, torch's row sums differ by 1 to 2 float32 ulps). The monodepth and the projection
  run in IEEE float32 whatever the caller's TF32 settings. `kept_points` returns the point each drawn
  pixel shows, and `prepare_intensity` equalises intensities as the dataset does.
- `backend/claim_modules.py`: loads the fork's `utils` and `model` for `score_frame.py` by file, under
  names of their own, since those generic names can belong to other packages in a host process.
- `backend/model/__init__.py`: the body of `get_model` moved to `build_model`, which builds a model
  without the process-wide cache; `get_model` caches what it builds, as before. A host that loads the
  monodepth model with `load_monodepth` frees it by dropping it, where `get_model` would keep it for the
  life of the process.
- `backend/utils/intensity_utils.py`: the equalisation of 1.7 and the lift of zero intensities to `1e-3`.
- `backend/test_images.py` (1.1, 1.2), `backend/test_losses.py` (1.3 to 1.6) and
  `backend/test_score_frame.py` (1.7 and the scorer): the properties above as tests (GPU), run from the
  repository's root with `python -m pytest backend/test_images.py backend/test_losses.py
  backend/test_score_frame.py`.

## 4. Build

- `backend/setup.py`: the `compute_70,code=sm_70` gencode is dropped; CUDA 13 no longer builds Volta.
- Build in place, without installing: `cd backend && python setup.py build_ext --inplace`.
- `.gitignore`: build products, and a line merged when the fork first extended the original file
  (`*.so__pycache__/`), split into `*.so` and `__pycache__/`.

## 5. The authors' calibration after the corrections

`backend/api/calibrate_offline.py` with `backend/config/default_kitti.json` (initial grid search, coarse
and fine random search), its `base_dir` set to a copy of the repository's KITTI frames 000000 and 000093,
from the configured initial guess 17.75° and 0.347 m off the ground truth, ends 0.235° / 0.083 m and
0.368° / 0.075 m from it: the angle of R_est R_gtᵀ and ‖t_est − t_gt‖ against
`example_dataset/KITTI/gt.json`, computed with SciPy and again from the quaternion by hand. Two runs
end at the same poses bit for bit, with byte-identical `results.json` and
`analyzed_results.json`, which the released kernels could not guarantee. The later split of `get_model`
into `build_model` (§3) moves the model's construction without changing it: VAPE's CLAIM loss is the
same bit for bit before and after it, on four ONCE frames at nine poses each.

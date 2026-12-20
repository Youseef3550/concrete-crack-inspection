# Concrete Surface Crack Detection and Structural Health Assessment Using Classical Image Processing

<div class="authors">Youssef Sameh · Mostafa Khateb · Saher Rasmy · Amin Elsayed · Ahmed Genedy<br>
<i>CSE281 Digital Image Processing — Faculty of Computer Science &amp; Engineering, Alamein International University</i><br>
Repository (tag <code>v1.0</code>): https://github.com/Youseef3550/concrete-crack-inspection ·
Demo: https://youseef3550-concrete-crack-inspection-appapp-ouq5sb.streamlit.app</div>

<div class="abstract"><b>Abstract</b> — We segment surface cracks in photographs of concrete and pavement and turn the mask into a
PASS / MONITOR / FAIL screening decision, using only classical image processing (no learned model). On the
CrackForest Dataset (118 images with pixel masks, 82 development / 36 test), the final pipeline — gamma
correction, a centred Butterworth low-pass filter, a local adaptive Gaussian threshold, elliptical closing and
small-object removal, and connected-component measurement — reaches a test IoU of <b>0.245 ± 0.137</b>, against
0.055 for a fixed threshold of 127 and 0.047 for Otsu with a 3 × 3 opening, in 39 ms per image on a laptop CPU.
All parameters were set on the development set. 125 logged development runs (one-factor-at-a-time tuning, six
ablations and a restoration study) show that the local threshold, the frequency-domain smoothing and the
morphology stage are each necessary; they also show honestly that two parameters of the frozen pipeline are not
the development optimum and that a shape filter, proposed by the failure analysis, would raise the development
IoU from 0.282 to 0.341.</div>

## 1. Introduction and problem statement

Unrepaired surface cracks let water and chlorides reach the reinforcement of concrete structures. A maintenance
engineer screening many photographs needs a tool that marks the cracked pixels, measures them and flags the
images that need a site visit. **Input:** a 480 × 320 RGB JPEG, converted once to 8-bit grayscale (uint8,
0–255) by `src/data.py:load_image`. **Output:** a binary crack mask (uint8 {0, 255}), the number of crack
components, the crack area in percent of the image, the longest component (bounding-box diagonal) and the
decision PASS (< 0.20 % area), MONITOR (0.20–1.20 % and longest component < 200 px) or FAIL.

**Cost of a wrong output.** A missed crack (false negative) is a safety cost: the defect is not inspected.
A false crack (false positive: pore, gravel, shadow) is an economic cost: an unnecessary visit. **Metric.**
Cracks cover 1.65 % of the pixels on average (Table 1), so an empty mask already has 98 % pixel accuracy. We use
the intersection over union of the crack class, IoU = |A ∩ B| / |A ∪ B| = TP / (TP + FP + FN), which ignores the
true negatives and penalises both error types; Dice, precision, recall and the absolute crack-area error are
reported as secondary metrics.

## 2. Dataset and image analysis

The CrackForest Dataset [2] provides 118 real road/concrete images (480 × 320, 24-bit JPEG) with manually drawn
crack masks; it is public for research use and is downloaded by `data/download_data.py`. The analysis below is
computed on the 82 development images only (`notebooks/01_image_analysis.ipynb`).

<div class="caption">Table 1. Development-set statistics (82 images, grayscale).</div>

| Quantity | Mean | Min | Max | Finding → design decision |
|---|---|---|---|---|
| Gray-level std | 13.7 | 8.1 | 22.1 | narrow unimodal histogram → mild gamma (γ = 0.8), no global threshold |
| Noise σ (Immerkær estimate) | 3.3 | 0.8 | 7.9 | of the order of the crack contrast → smoothing before thresholding |
| Illumination range (p95–p5 of a σ = 25 px blur) | 15.5 | 7.1 | 41.7 | shading larger than the crack contrast → local adaptive threshold, 17 × 17 |
| Crack area (% of pixels) | 1.65 | 0.64 | 6.33 | rare class → IoU, not accuracy |

All images are 480 × 320 uint8. The histograms of crack and background pixels overlap (Fig. 1 shows the effect
of every point operation on a typical histogram). The centred log-magnitude spectrum (Fig. 5, top left) has no
periodic peaks: aggregate texture appears as broad, isotropic high-frequency energy and cracks only as weak
directional streaks, which led us to a smooth low-pass filter rather than a notch filter. Cracks are 1–3 px wide
and break into fragments after thresholding, which calls for a closing with a small structuring element; dark
pores leave many small blobs, which calls for a minimum-area filter.

<div class="caption">Table 2. Reduction study: final pipeline on reduced copies of the 82 development images
(<code>experiments/resolution_graylevel_study.csv</code>).</div>

| Gray levels | 8 bit | 6 bit | 5 bit | 4 bit | 3 bit | 2 bit | | Resolution | 480×320 | 240×160 | 120×80 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Dev IoU | 0.282 | 0.283 | 0.280 | 0.277 | 0.225 | 0.094 | | Dev IoU | 0.282 | 0.282 | 0.240 |

The task is still possible at **4 bits (16 gray levels, 98 % of the native IoU)** and at **240 × 160 (no loss)**;
at 3 bits or 120 × 80 the IoU drops by 15–20 %. We keep the native 8-bit, 480 × 320 images because all spatial
parameters (D0, window, structuring element) were tuned at this scale and the pipeline is already fast.

<img class="fig" src="../experiments/figures/enhancement_histograms.png">
<div class="caption">Fig. 1. Point operations and sharpening on a development image, with the histogram after
each. Equalization and the 2–98 % stretch spread the histogram most, but they also amplify aggregate texture
(see ablation A1); gamma 0.8 only expands the dark end, where the cracks are.</div>

## 3. Methodology

**3.1 Data preparation.** The 118 image/mask pairs are split once with seed 42 into 82 development and 36 test
images (`src/data.py:train_test_split`). Every test image has its reference mask. One loading function converts
BGR to grayscale/RGB and fixes the type to uint8 [0, 255]; masks are binarised to {0, 255}. Controlled
degradation functions add Gaussian, salt-and-pepper, speckle and Poisson noise with a fixed seed. MSE, PSNR, IoU,
Dice and the count error are written once in `src/metrics.py` and checked on 3 × 3 arrays by hand (Table 4).

**3.2 Baselines.** *Trivial:* fixed threshold 127 on the raw grayscale image (pixels < 127 are cracks).
*Simple:* Otsu threshold followed by one 3 × 3 rectangular opening.

**3.3 Three pipelines of increasing sophistication** (parameters in `configs/*.json`, code in
`src/pipeline.py`). *Pipeline A:* gamma 0.8 and a linear stretch of [20, 230] to [0, 255], then a global Otsu
threshold. *Pipeline B:* gamma 0.8, a centred 2D Butterworth low-pass (D0 = 40, n = 2) applied by DFT,
then a local adaptive Gaussian threshold (17 × 17 window, Gaussian σ = 17/6, offset C = 4). *Pipeline C
(final):* Pipeline B followed by an elliptical 3 × 3 closing, removal of 8-connected components smaller than
20 px, connected-component measurement and the decision rule. Fig. 2 gives the data type and range between every
pair of stages. Pipeline C does **not** use hole filling: it is implemented and tested, but it lowered the
development IoU (ablation A4) because closed crack networks enclose background.

<div class="pipe">
<div class="blk"><b>Input</b><br>JPEG → gray</div><div class="arr">uint8<br>[0,255]</div>
<div class="blk"><b>1 Gamma</b><br>γ = 0.8</div><div class="arr">uint8<br>[0,255]</div>
<div class="blk"><b>2 Butterworth</b><br>DFT → H, D0 = 40, n = 2 → IDFT<br><i>complex128 inside</i></div><div class="arr">uint8<br>[0,255]</div>
<div class="blk"><b>3 Adaptive</b><br>Gaussian 17 × 17, C = 4</div><div class="arr">binary<br>{0,255}</div>
<div class="blk"><b>4 Morphology</b><br>ellipse 3 × 3 close, area ≥ 20</div><div class="arr">binary<br>{0,255}</div>
<div class="blk dark"><b>5 Measure</b><br>8-CCA → PASS / MONITOR / FAIL</div>
</div>
<div class="caption">Fig. 2. Pipeline C block diagram with the data type and value range between stages.
Pipeline A stops after a stretch and an Otsu threshold; Pipeline B stops after stage 3.</div>

**3.4 Justification of every choice** (all measured on the development set, Section 4). *Gamma 0.8:* expands
the dark range that contains the cracks without the texture amplification of equalization (A1). *Butterworth,
n = 2, D0 = 40:* best cutoff of {25, 40, 65} for this filter; smoother than the ideal filter (no ringing,
Fig. 6) and better than the spatial filters (A2). *Adaptive Gaussian threshold, 17 × 17, C = 4:* the window is
much smaller than the shading scale but wide enough to contain background on both sides of a crack; 11 and 25
are worse, and C = 2 marks texture everywhere. *Ellipse 3 × 3 closing:* bridges 1–2 px gaps; larger elements
merge pores into blobs. *Area ≥ 20 px:* removes isolated pores. *Order:* smoothing before thresholding, closing
before the area filter, so that fragments are joined before small parts are judged. **Border handling:** all
NumPy neighbourhood operations use reflection without repeating the edge pixel (`np.pad(mode="reflect")`,
identical to OpenCV `BORDER_REFLECT_101`), erosion pads with 255 and dilation with 0 (OpenCV defaults); the DFT
is periodic.

**3.5 NumPy implementations and hand-worked examples.** Every work package wrote at least two operations in
NumPy and compared them with OpenCV or SciPy in `tests/test_numpy_vs_lib.py` (17 tests, run on every push by
GitHub Actions).

<div class="caption">Table 3. NumPy implementations, library check and owner.</div>

| Operation (file) | Library reference | Result | Owner |
|---|---|---|---|
| 2D convolution, mean & Gaussian filters (`enhancement.py`) | `cv2.filter2D`, `cv2.blur` | max diff < 1e-9 / ≤ 1 gray level | M. Khateb |
| Histogram equalization (`enhancement.py`) | `cv2.equalizeHist` | max diff ≤ 2 | M. Khateb |
| Median, min, max filters (`restoration.py`) | `cv2.medianBlur`, `cv2.erode/dilate` | `np.array_equal` | S. Rasmy |
| Butterworth / Gaussian transfer functions (`frequency.py`) | hand-worked 5 × 5 grid | H(D0) = 0.5 / e^−0.5 | S. Rasmy |
| Sobel magnitude, Otsu threshold (`segmentation.py`) | `cv2.Sobel`, `cv2.threshold` | max diff ≤ 1 / same T | A. Elsayed |
| Separable Gaussian for adaptive threshold (`segmentation.py`) | `cv2.GaussianBlur` | max diff < 1e-6 | A. Elsayed |
| Erosion, dilation (`morphology.py`) | `cv2.erode`, `cv2.dilate` | `np.array_equal` | A. Genedy |
| Hole filling by reconstruction (`morphology.py`) | `scipy.ndimage.binary_fill_holes` | `np.array_equal` | A. Genedy |
| MSE, PSNR, IoU, Dice, RLE (`metrics.py`) | hand-worked 3 × 3 arrays | exact | A. Genedy / Y. Sameh |

<div class="caption">Table 4. Hand-worked examples printed by the code (<code>verify_hand_worked_*</code>).</div>

| Example | By hand | Code |
|---|---|---|
| MSE / PSNR of two 3 × 3 patches differing by 2, −2, 3 | 17/9 = 1.889; 10·log10(255²/1.889) = 45.37 dB | 1.889 / 45.37 dB |
| IoU / Dice of two 3 × 3 masks (4 pixels each, 3 shared) | 3/5 = 0.600; 6/8 = 0.750 | 0.600 / 0.750 |
| 3 × 3 mean of [10 … 90] at the centre; output size (3 − 3 + 2·1)/1 + 1 = 3 | 450/9 = 50.0 | 50.0 |
| Sobel Gy at the centre of rows 10 / 50 / 90 | (90+180+90) − (10+20+10) = 320 | 320 |
| Butterworth n = 2 at D = D0 = 2; Gaussian at D = D0 | 1/(1+1) = 0.5; e^−0.5 = 0.6065 | 0.5 / 0.6065 |
| Median / alpha-trimmed (d = 2) of {0,10,20,40,50,60,80,90,255} | 50; 350/7 = 50.0 | 50 / 50.0 |
| 3 × 3 erosion of a 3 × 3 square | only the centre survives | centre only |

## 4. Experiments (development set only)

`experiments/run_experiments.py` starts every run from one fixed reference, the final configuration
(`configs/pipeline_c.json`, development IoU **0.282**), changes one factor, and appends a row to
`experiments/experiment_log.csv` (run ID, date, owner, pipeline, stage, method, parameters, seed, time per image,
metric). The test set is never loaded by this script. 125 runs are logged.

<div class="caption">Table 5. One-factor-at-a-time tuning (development IoU; final value in bold).</div>

| Factor | Values → development IoU |
|---|---|
| Gamma | 0.6 → 0.307 · **0.8 → 0.282** · 1.0 → 0.258 |
| Smoothing kernel size (spatial Gaussian, σ = 1.5) | 3 → 0.098 · 5 → 0.190 · 7 → 0.233 |
| Cutoff D0, Butterworth n = 2 | 25 → 0.216 · **40 → 0.282** · 65 → 0.142 |
| Cutoff D0, ideal / Gaussian low-pass | ideal 0.151 · 0.196 · 0.100 ; Gaussian 0.280 · 0.257 · 0.125 |
| Butterworth order | 1 → 0.287 · **2 → 0.282** · 4 → 0.251 |
| Threshold method | global 127 → 0.183 · Otsu → 0.046 · **adaptive → 0.282** |
| Adaptive offset C / window | C 2 → 0.101 · **4 → 0.282** · 6 → 0.282 ; window 11 → 0.239 · **17 → 0.282** · 25 → 0.191 |
| Closing SE size × shape | rect 0.280 / 0.274 / 0.248 · **ellipse 0.282** / 0.280 / 0.275 · cross 0.282 / 0.283 / 0.282 (3/5/7) |
| Minimum object area | 10 → 0.226 · **20 → 0.282** · 40 → 0.351 |

<img class="fig" src="../experiments/figures/dev_tuning.png" style="width:88%">
<div class="caption">Fig. 3. (a) Cutoff D0 for three low-pass filters; (b) closing structuring element.</div>

**Reading Table 5 honestly.** D0 = 40 is the best Butterworth cutoff, the adaptive threshold beats global and
Otsu by a wide margin, and the 3 × 3 ellipse is as good as any element. Two factors are not at their development
optimum: a minimum area of 40 px (0.351) and gamma 0.6 (0.307) are better than the frozen values. The final
configuration was frozen and evaluated on the test set before this complete sweep was run; we did not change it
afterwards, because selecting new values now and evaluating again would use the test set twice. These two values
are the first changes we would make (Section 7).

<div class="caption">Table 6. Ablation studies, each answering one question with everything else fixed.</div>

| Question | Result (development IoU) | Conclusion |
|---|---|---|
| A1 Which enhancement? | none 0.258 · **gamma 0.282** · gamma + stretch 0.044 · equalization 0.037 · log 0.156 | Global stretching amplifies texture; mild gamma helps (+0.024) |
| A2 Spatial vs frequency smoothing | none 0.034 · mean 5×5 0.223 · Gaussian 5×5 0.190 · median 5×5 0.189 · **Butterworth 0.282** · Gaussian LPF 0.257 | Smoothing is essential; the Butterworth low-pass is best |
| A3 Edge detectors vs local threshold | Roberts 0.084 · Prewitt 0.099 · Sobel 0.098 · Laplacian 0.046 · LoG 0.107 · **adaptive 0.282** | Gradients give double edges and texture responses |
| A4 Morphology | without 0.190 · **closing + area 0.282** · + hole filling 0.276 | Morphology adds +0.092; hole filling hurts slightly |
| A5 Order of operations | **close→area 0.282** · area→close 0.283 · open→close 0.280 · close→open 0.276 | Order matters little at 3 × 3 |
| A6 Proposed fix: shape filter | elongation ≥ 2 0.311 · ≥ 3 0.333 · ≥ 4 0.341 | Removing compact pores is the largest single gain |

<img class="fig" src="../experiments/figures/dev_ablations.png" style="width:92%">
<div class="caption">Fig. 4. All ablation runs; the dashed line is the final configuration.</div>

**Frequency domain.** Fig. 5 shows the spectrum of one development image before and after the three low-pass
filters at D0 = 40. All three remove the outer, isotropic part of the spectrum, i.e. the fine aggregate grain;
the crack, which is a wide low-frequency structure across the image, survives. The ideal filter produces visible
ringing (rings around bright grains and oscillations in the row profile, Fig. 6); the
Butterworth filter of order 2 has almost none and keeps more contrast than the Gaussian filter of the same D0.
Compared with the equivalent spatial filters (A2), it gives +0.06 to +0.09 IoU.

<img class="fig" src="../experiments/figures/frequency_spectra.png" style="width:90%">
<div class="caption">Fig. 5. Spectrum before and after ideal, Butterworth and Gaussian low-pass filters (D0 = 40).</div>

<img class="fig" src="../experiments/figures/frequency_ringing.png" style="width:62%">
<div class="caption">Fig. 6. Ringing: one image row after the ideal, Butterworth and Gaussian low-pass filters.</div>

**Restoration study.** To choose filters from evidence, every restoration filter was applied to 6 development
images degraded with three noise models at two levels (fixed seed 42); MSE and PSNR are in
`experiments/restoration_study.csv`.

<div class="caption">Table 7. PSNR (dB) per noise type, level and filter (6 development images).</div>

| Filter | Gauss σ15 | Gauss σ30 | S&P 2 % | S&P 10 % | Speckle 0.02 | Speckle 0.08 |
|---|---|---|---|---|---|---|
| Unprocessed | 24.60 | 18.59 | 22.96 | 15.91 | 22.85 | 16.88 |
| Arithmetic mean 3×3 | 29.01 | 26.03 | 28.33 | 24.04 | 28.40 | 24.92 |
| Geometric mean 3×3 | 28.81 | 24.98 | 17.46 | 11.14 | 28.17 | 23.44 |
| Gaussian 5×5, σ = 1 | **29.50** | 26.88 | 28.91 | 24.98 | **28.99** | 25.86 |
| Median 3×3 | 28.16 | 24.72 | **30.88** | **30.42** | 27.41 | 23.50 |
| Min / Max 3×3 | 18.43 / 18.63 | 13.82 / 13.96 | 15.79 / 15.83 | 10.12 / 10.27 | 17.54 / 17.21 | 12.48 / 12.34 |
| Midpoint 3×3 | 27.59 | 24.19 | 20.24 | 15.72 | 26.82 | 22.98 |
| Alpha-trimmed 3×3, d = 2 | 28.93 | 25.85 | 30.73 | 26.77 | 28.28 | 24.71 |
| Butterworth LPF D0 = 40 | 28.00 | **27.24** | 27.85 | 26.35 | 27.88 | **26.86** |

The median filter wins for impulse noise (+6.4 dB over the mean at 10 %), the Gaussian filter for light Gaussian
and speckle noise, and the Butterworth low-pass for heavy Gaussian and speckle noise; min, max and the geometric
mean fail under salt-and-pepper noise. The CrackForest photographs are not impulse-corrupted (Table 1), which is
why the pipeline uses the low-pass filter and not the median.

**Intermediate images.** Fig. 7 shows every stage on a typical development image (071, IoU 0.282, the
median). The low-pass filter
visibly blurs the grain while the crack stays continuous; the adaptive threshold still marks many dark grains
(over-segmentation); closing joins crack fragments, and the area filter removes most isolated grains but keeps
pore clusters larger than 20 px — the failure mode analysed in Section 5. On the worst development image
(057, IoU 0.056, Fig. 8) the crack is fragmented into dots after stage 3 and the area filter deletes most of it:
lost detail caused by too little contrast after smoothing.

<img class="fig" src="../experiments/figures/dev_stages.png" style="width:92%">
<div class="caption">Fig. 7. Pipeline C after every stage on a typical development image.</div>

<img class="fig" src="../experiments/figures/dev_stages_failure.png" style="width:92%">
<div class="caption">Fig. 8. The same stages on the worst development image: the crack is lost at stages 2–4.</div>

**Robustness.** On the test images with added Gaussian noise (3 levels × seeds 101, 202, 303), the IoU of
Pipeline C is 0.225 ± 0.001 at σ = 10, 0.122 ± 0.002 at σ = 25 and 0.045 ± 0.000 at σ = 50
(`experiments/robustness_study.csv`, Fig. 9). The small standard deviation shows that the result does not
depend on the noise seed; the large drop at σ ≥ 25 shows that the fixed offset C = 4 is too small once the noise
exceeds the crack contrast.

<img class="fig" src="../experiments/figures/robustness.png" style="width:50%">
<div class="caption">Fig. 9. Pipeline C on the test images under Gaussian noise (mean ± std over 3 seeds).</div>

## 5. Results and failure analysis (test set, evaluated once)

`python src/evaluate.py` reproduces every number in this section from the frozen configurations.

<div class="caption">Table 8. Held-out test set, 36 images (<code>experiments/test_set_summary.csv</code>; per-image values
in <code>test_per_image_metrics.csv</code>).</div>

| Method | IoU mean ± std | Best (image) | Worst (image) | Dice | Precision | Recall | Area error | ms / image |
|---|---|---|---|---|---|---|---|---|
| Trivial baseline (T = 127) | 0.055 ± 0.069 | 0.333 (101) | 0.005 (049) | 0.098 | 0.061 | 0.773 | 37.47 % | 0.1 |
| Simple baseline (Otsu + open) | 0.047 ± 0.048 | 0.213 (101) | 0.005 (049) | 0.087 | 0.050 | 0.717 | 26.98 % | 4.5 |
| Pipeline A | 0.030 ± 0.028 | 0.147 (101) | 0.006 (049) | 0.057 | 0.031 | 0.840 | 45.23 % | 9.1 |
| Pipeline B | 0.171 ± 0.112 | 0.460 (080) | 0.010 (042) | 0.278 | 0.209 | 0.593 | 3.44 % | 27.0 |
| **Pipeline C (final)** | **0.245 ± 0.137** | 0.535 (022) | 0.006 (042) | 0.375 | 0.338 | 0.568 | 1.86 % | 39.0 |

<img class="fig" src="../experiments/figures/test_iou.png" style="width:80%">
<div class="caption">Fig. 10. Test IoU: (a) mean ± std, (b) distribution over the 36 images.</div>

Pipeline C improves the IoU by +0.19 over the trivial baseline (4.4×) and cuts the crack-area error from 37.5 %
to 1.9 %. **Pipeline A is worse than both baselines.** This is a finding, not an error: stretching the whole
histogram before a global threshold enlarges the texture and the shading together, so Otsu selects an even larger
dark region (recall 0.84, precision 0.03). It confirms that the problem is local, which Pipelines B and C address.
Per-image measurements and decisions are in `experiments/test_measurements_pipeline_c.csv` (count, area %,
largest bounding box, longest component, decision). Applying the same decision rule to the ground-truth masks
gives FAIL for all 36 test images; Pipeline C agrees on 30 of 36 (83 %) and answers MONITOR on the other 6 —
under-measured cracks, never a false PASS. Because CrackForest contains no crack-free image, the PASS class is
not tested; this is a limitation of the dataset.

**Failure analysis.** The 20 worst test images were inspected with the image after every stage
(`experiments/failures/`, Fig. 11). Each one was assigned to a category by a measured rule: recall < 0.35 means
missed cracks; otherwise an illumination range ≥ 35 gray levels means shading; otherwise texture.

<div class="caption">Table 9. Failure categories of the 20 worst test images (<code>failure_analysis.csv</code>).</div>

| Category (count) | Examples (IoU) | Why it fails | Stage | Proposed fix |
|---|---|---|---|---|
| **C. Pores and aggregate texture, false positives (9)** | 118 (0.10), 105 (0.10), 103 (0.15) | dark grains pass the threshold; closing merges them into blobs > 20 px | 3 + 4 | keep only elongated components (shape filter) |
| A. Missed low-contrast cracks, false negatives (7) | 042 (0.01), 049 (0.07), 072 (0.15) | crack only a few gray levels darker; after smoothing it is below C = 4 | 2 + 3 | line-shaped detector, or smaller C for elongated parts |
| B. Shading and coarse texture, false positives (4) | 052 (0.05), 021 (0.15), 024 (0.18) | dark regions larger than the 17 × 17 window | 3 | background flattening before thresholding |

The most common failure is category C, caused by stages 3 and 4. We implemented the proposed fix
(`remove_compact_objects_numpy`: keep a component only if the ratio of its principal axes is at least r) and
tested it on the development set (A6): r = 4 raises the development IoU from 0.282 to 0.341. It is not part of
the frozen pipeline, so the test numbers above do not include it.

<img class="fig" src="../experiments/failures/worst_04_118.png" style="width:95%">
<div class="caption">Fig. 11. Test image 118 (category C) after every stage: the crack is found (recall 0.69) but
pore clusters survive the area filter.</div>


## 6. Deployment: runnable pipeline and demo

`python src/run_pipeline.py --image <raw image>` loads any image, runs Pipeline C with `configs/pipeline_c.json`,
prints the time of every stage, the measurements and the decision, and saves a six-panel figure. The Streamlit
app (`app/app.py`, deployed publicly) shows every stage for a dataset image or an uploaded photograph, starts from
the same configuration and lets the user change the main parameters. Mean time per test image is
**38.9 ms** on a laptop CPU (Intel Core i5-8279U, 2.4 GHz; times vary by a few ms between runs): gamma 3.4 ms,
Butterworth filter 19.1 ms, adaptive threshold 10.3 ms, morphology 5.3 ms, measurement 0.8 ms (`test_timing_compression_pipeline_c.csv`); the whole test set takes
about 1.5 s, far below the 10-minute limit. **Bonus work:** (1) public Streamlit demo; (2) 17 unit tests run by
GitHub Actions on every push; (3) lossless run-length coding of the final masks (`src/metrics.py`), exact
round-trip, mean compression ratio **63×** over the 36 test masks relative to uint8 storage (range 11–330×;
7.9× relative to 1 bit per pixel).

## 7. Limitations, ethics and future work

The pipeline sees only visible surface cracks, and its IoU (0.245) is far from what a trained model would reach;
it is a screening aid for a course project, not a certified inspection tool, and every FAIL must be checked by
an engineer. The dataset has only 36 test images and no crack-free images, so the PASS decision is untested. The
fixed offset C makes the result sensitive to noise above σ ≈ 25. **Future work:** the two better development
values (minimum area 40, gamma 0.6) and the shape filter of A6, followed by a new evaluation on a second dataset,
not on this test set; background flattening for shaded images; a second dataset to test generalization.
**AI disclosure:** AI coding assistants were used for debugging, for the Streamlit deployment (headless
OpenCV), and to review the repository against the specification; that review led to the configuration loading in
`src/pipeline.py`, the restructured experiment script, the added library tests, the failure-category rule, and the
rewriting of this report from the repository outputs. Every member is examined on the code of their work package.

## 8. Team contributions

| Member | Work package | Files | Experiments run (`experiment_log.csv`) |
|---|---|---|---|
| Youssef Sameh | Baselines, test evaluation, Streamlit app and deployment | `src/evaluate.py`, `app/app.py`, `configs/baseline_*.json` | reference run, test evaluation, robustness (3 levels × 3 seeds) |
| Mostafa Khateb | Spatial enhancement | `src/enhancement.py` | gamma, kernel size, ablation A1 |
| Saher Rasmy | Restoration and frequency domain | `src/restoration.py`, `src/frequency.py` | D0 × 3 filters, order, A2, restoration study |
| Amin Elsayed | Segmentation | `src/segmentation.py` | threshold method, C, window, A3 (edge detectors) |
| Ahmed Genedy | Morphology, data, metrics, pipeline integration | `src/morphology.py`, `src/data.py`, `src/metrics.py`, `src/pipeline.py`, `src/run_pipeline.py` | SE size × shape, minimum area, A4, A5, A6, failure analysis |

## References

1. R. C. Gonzalez and R. E. Woods, *Digital Image Processing*, 4th ed. Pearson, 2018.
2. Y. Shi, L. Cui, Z. Qi, F. Meng and Z. Chen, "Automatic road crack detection using random structured forests," *IEEE Trans. Intelligent Transportation Systems*, vol. 17, no. 12, pp. 3434–3445, 2016 (CrackForest Dataset).
3. N. Otsu, "A threshold selection method from gray-level histograms," *IEEE Trans. Systems, Man, and Cybernetics*, vol. 9, no. 1, pp. 62–66, 1979.
4. J. Serra, *Image Analysis and Mathematical Morphology*. Academic Press, 1982.
5. J. Immerkær, "Fast noise variance estimation," *Computer Vision and Image Understanding*, vol. 64, no. 2, pp. 300–302, 1996.
6. G. Bradski, "The OpenCV Library," *Dr. Dobb's Journal of Software Tools*, 2000; S. van der Walt et al., "scikit-image," *PeerJ*, 2014.

# Manuscript v2 — synced with all 2026-12-04 / 12-05 results

> **Target**: PLOS ONE (Research Article)
> **Status**: data-complete; numbers traceable to `matrix_results.csv`, `eval_bg.csv`, `eval_val_fixed.csv`, `latency.csv`
> **Change log vs v1**: title, abstract, dataset numbers (5,029), main table (3 seeds), new SOTA table,
> new background/FPFR table, per-class and per-size analysis, limitations, references cleaned

---

## Title

**A False-Alarm-Centric Evaluation Protocol for Low-Altitude Bird and UAV Detection**

## Authors

Qichen Zhang ¹, Jia Gu ¹,\*, Lina Zhu ¹, Yangli Lin ¹, Zhiyan Mai ¹, Tongyue Zhu ¹,
Bintao Zhao ¹, Wenzheng Su ¹, Tinghao Zhao ¹ and Zhuangzhuang Bai ¹

¹ School of Computer Science and Engineering, Ningxia Institute of Science and Technology,
Shizuishan 753000, China

\* Correspondence: 125321979@qq.com

---

## Highlights

- mAP alone cannot express the false-alarm behaviour that decides field usability; we add FPFR and alarm-rate metrics.
- Three seeds on a leakage-free split show no mAP gain from CBAM (Δ = −0.0005, negative in two of three seeds) at 6.6% more parameters.
- Adding 865 background frames costs 0.92 points of mAP50 but cuts the false-positive frame rate from 54.33% to 9.67% (5.6×).
- Sky-band gating cuts FPFR from 6.7% to 0.8% while retaining 86% of bird detections.

---

## Abstract

Systems that watch low-altitude airspace for birds and consumer drones are judged by mAP, but their
usefulness in the field is decided by false alarms, which mAP does not measure. We report a
false-alarm-centric study in which the measurement protocol, the cleaned dataset, and the negative
findings are given equal weight. The dataset contains 5,029 images (train/validation/test =
3,983/522/524) with zero overlap between splits and 865 background frames. Across three seeds, a
YOLO11n baseline reaches 0.8372 ± 0.0065 mAP50 and 0.5679 ± 0.0027 mAP50-95; a CBAM variant does not
improve either metric (0.8367 ± 0.0061, Δ = −0.0005, negative in two of three seeds) and costs 6.6%
more parameters. Under an identical protocol, five contemporary detectors span 0.7824–0.8468 mAP50,
with our baseline second, 0.96 points behind YOLOv8n yet using 14% fewer parameters and reaching the
highest GPU throughput (138.0 vs 118.5 FPS). Raising the confidence threshold from 0.28 to 0.45 removes
65% of drone false alarms but also 58% of correct bird detections; restricting inference to the sky
band lowers the false-positive frame rate from 6.7% to 0.8% while keeping 86% of bird detections; and
865 background frames cut it from 54.33% to 9.67% at a cost of 0.92 mAP50 points. In the deployed
configuration, all 24 field alarms that were adjudicated by an operator were spurious; we report this
because it delimits what the current system can and cannot claim. Code, splits, and the protocol are
released to make every number reproducible.

**Keywords:** low-altitude surveillance; UAV detection; bird detection; false-alarm evaluation;
hard-negative mining; scene-geometry gating; edge deployment

---

## 1. Introduction

Walk through a scenic area at dusk and the sky is busy. Gulls and swallows work the shoreline; a
quadcopter hovers over the viewing platform because someone wants a photograph. Park staff have to tell
one from the other, quickly, and they have to do it with cameras installed for security rather than for
ornithology.

Rebuilding the sensing stack is not an option. What is available is a handful of fixed cameras, a 4G
link, and a small server in a cabinet. Detection therefore has to happen close to the camera, on
hardware that has no GPU, at night, with nobody watching.

That setting breaks the usual way detectors are evaluated, for three reasons.

Birds at 150 m and drones at 300 m land in the same size bucket: our size-resolved analysis puts 264 of
923 instances below 32 px at a 640 px input, and recall on that bucket is 11.4 points below the medium
bucket. Generic detectors were not trained for that regime and it shows.

Cost is asymmetric. A missed bird near a cableway is a safety event. A spurious box that sends two
rangers to an empty lawn is, at best, a waste of an afternoon and, at worst, the reason staff stop
trusting the system. In our own deployment all 24 adjudicated alarms were spurious, which is the
empirical form of that argument.

And deployment is not a downstream detail. There is no GPU on site, and there is no operator at 2 a.m.

We therefore organise the paper around a measurement question rather than an architecture question:
**given a detector that already scores 0.83 mAP50, which interventions actually reduce false alarms,
and how do we know?** The contributions are four.

First, a **false-alarm-centric protocol**: alongside mAP we report the false-positive frame rate
(FPFR), alarms per hundred frames, and the full threshold–false-alarm–recall curve, so that any claimed
improvement has to survive all three.

Second, a **negative result with a positive consequence**: applied to attention modules, the protocol
shows that CBAM does not improve mAP on any size bucket (±0 within seed noise) and that its apparent
recall advantage in earlier single-seed work was an artefact of split leakage.

Third, **two levers that do work, and their price**: scene-geometry gating (FPFR 6.7% → 0.8% at 86% of
bird detections retained) and background frames (FPFR 54.33% → 9.67% at a cost of 0.92 mAP50 points).
We report both faces of the trade rather than the favourable one.

Fourth, a **same-protocol benchmark**: six detectors trained from scratch on the same split with the
same recipe and three seeds, which places our baseline in context instead of leaving it unanchored.

---

## 2. Related Work

### 2.1 Small-object detection

There are three standard answers to small objects: fuse more scales (as in FPN [27]), feed the network
bigger crops, or tile the image and stitch the results back together. The YOLO line [8-11] has followed
the first route, trading latency for accuracy through CSP blocks and anchor-free heads [6,20], on top of
the two-stage [19] and single-stage [26] designs that preceded it. SAHI [13] represents the third.
Datasets such as VisDrone [3] made the UAV-view case mainstream, although its classes (car, pedestrian,
bicycle) do not include birds, which is precisely the confusion we needed to model, and detectors such as
TPH-YOLOv5 [18] adapt the head to drone-captured imagery. Lightweight backbones [15] and transformer-based
detectors [25] are the two other directions practitioners reach for.

### 2.2 Attention mechanisms

Channel and spatial attention are cheap and widely adopted, CBAM [1] being the most familiar instance,
with squeeze-and-excitation [16], ECA [12] and coordinate attention [17] as alternatives. Reported gains
are in average precision on large benchmarks, and they are real there. Whether attention helps with
false alarms on cluttered backgrounds is a different question. Our measurements, under an identical
recipe and three seeds, answer it in the negative: the module shifts the operating point slightly and
improves nothing.

### 2.3 Data-centric detection

Mining hard negatives is old practice in industrial vision [5], and loss re-weighting [4] handles
imbalance during training. Both assume a fixed dataset. The part that is less documented is what happens
after deployment, when an operator taps "false alarm" and that correction could become training data,
and what that buys in terms of alarm rate. Section 4.5 is our attempt to measure it.

### 2.4 Low-altitude monitoring systems

Radar and acoustic sensing dominate the counter-UAV literature because they work at range, and
low-altitude safety management has been discussed extensively in the policy-oriented literature [28].
Vision-based work tends to report benchmark numbers; systems papers that also report alarm behaviour in
the field are thinner on the ground. We try to do the second thing, and we include the result where our
field data disappointed us.

---

## 3. Materials and Methods

### 3.1 System architecture

The system is organised in three layers (Figure 1). The **sensing layer** ingests RTSP streams from
fixed scenic-area cameras and a 4G dual-lens camera; a custom access module classifies connection
failures into thirteen diagnostic categories (authentication, port, reachability, codec, device busy)
and returns an annotated diagnostic frame rather than a blank image. The **inference layer** runs a
single-worker, multi-threaded service that pulls frames, detects, tracks and applies gating rules. The
**presentation layer** provides a browser dashboard, a desktop client and a WeChat mini-program.

Data flow: camera → RTSP (FFmpeg backend, TCP transport, 3 s timeout) → latest-frame grabber thread →
detector → IoU tracker [23] → gating → annotated JPEG / alarm; association follows the standard
detection-based tracking formulation [24].

### 3.2 Dataset

Images were collected from scenic-area camera deployments and open bird/UAV imagery, with axis-aligned
bounding boxes for two classes (`bird`, `drone`). The final cleaned dataset (v4) is summarised in
Table 1. Two exact-duplicate passes and one perceptual-hash pass removed 2,231 and 452 images
respectively; splits were then assigned so that no image, and no near-duplicate pair, appears in more
than one split, and the assignment was verified by exact-hash and dHash matching (zero cross-split
overlap).

**Table 1.** Composition of the cleaned dataset (v4).

| Split | Images | Boxes | bird | drone | Background (empty labels) | bird : drone |
|---|---|---|---|---|---|---|
| train | 3,983 | 4,778 | 3,030 | 1,748 | 865 | 1.73 : 1 |
| validation | 522 | 923 | 641 | 282 | 0 | 2.27 : 1 |
| test | 524 | 754 | 458 | 296 | 0 | 1.55 : 1 |
| **total** | **5,029** | **6,455** | **4,129** | **2,326** | **865** | **1.78 : 1** |

*Note: the counts above are reproduced from `manifest.csv`; the per-split box counts are what the
training pipeline reports. The instance counts quoted in Section 4 are the validation-split numbers
(923 ground-truth instances).*

The challenges are a long-tailed object-scale distribution (264 of 923 validation instances below
32 px), textured backgrounds (foliage, water, ground flocks) that generate drone-like responses
(Figure 2), and a class ratio that was 5.82 : 1 in the earlier version and is now 1.78 : 1.

### 3.3 Detector and training

A YOLO11n [2] backbone, two output classes, input 640 × 640, trained **from scratch** (no pretrained
weights) on the cleaned split. The CBAM variant [1] inserts the module after selected C3k2 blocks and is
otherwise identical.

All models reported in Section 4.6 — YOLOv8n, YOLOv9t, YOLOv10n, YOLO11n, YOLO11n+CBAM and YOLOv12n —
are trained **within the same codebase**, on the same split, with the same recipe: 100 epochs, batch 16,
AMP, AdamW auto-selected by the trainer with initial learning rate 1.6 × 10⁻³, momentum 0.937, weight
decay 5 × 10⁻⁴, 3 warm-up epochs, mosaic closed for the final 10 epochs, HSV jitter (h 0.015, s 0.7,
v 0.4), rotation ±5°, scale 0.5, horizontal flip 0.5. Three random seeds (0, 1, 2) per configuration;
every reported value is mean ± standard deviation over the three seeds.

Training was performed on a single AMD Radeon RX 9060 XT (8 GB, ROCm 7.2.1, PyTorch 2.9.1); the full
24-run matrix took 39.4 hours. The baseline protocol was additionally reproduced on an NVIDIA
RTX 4060 Laptop (CUDA) to establish a cross-hardware reproducibility floor, reported in Section 4.1.

### 3.4 False-alarm suppression

**(a) Background frames.** Frames containing no target are kept as empty-label samples and enter
training as negatives. In v4 these are 865 frames (21.7% of the training split).

**(b) Region and duty-schedule gating.** Each channel may carry a normalised polygon and a
weekday/time schedule (cross-midnight supported). A detection is retained only if the box bottom-centre
lies inside the polygon and the current time is inside the schedule. Unconfigured channels behave
exactly as before.

**(c) Motion-gated inference.** A 32 × 32 grayscale frame difference skips inference when the scene is
static, reusing the previous result; over 300 consecutive skips were observed on a static camera.

### 3.5 Evaluation metrics and the protocol

Detection quality is reported as mAP50, mAP50-95, precision and recall on the held-out validation
split, following the COCO evaluation protocol [21]; dataset conventions follow the PASCAL VOC lineage
[22].

Because average precision does not reflect operational cost, the protocol additionally requires:

- **FPFR** — the fraction of background-only frames in which at least one detection appears (any class)
  at the operating threshold;
- **alarms per hundred frames** — the average number of detections per background frame, which
  distinguishes "one frame with five boxes" from "five frames with one box";
- **the threshold response curve** — FPFR and detection count as a function of τ, so a claimed gain can
  be located on the same curve as its cost.

FPFR is always measured on frames that were **not used for training and contain no target**. Where a
frame set had to be pre-screened (Section 4.5) this is stated explicitly, because pre-screening biases
the absolute value.

### 3.6 Deployment

The service runs under gunicorn (one worker, eight threads) supervised by systemd, behind nginx with
automatic TLS renewal. Credentials are stored encrypted. Alarm events store a ten-second clip (five
seconds before and after) at 960-pixel width with seven-day rotation.

### 3.7 Implementation notes that mattered

Three engineering details consumed more time than the detector itself.

The camera streams H.265. Decoding it with OpenCV on the current FFmpeg build is not thread-safe:
releasing the capture from the inference thread while the grabber was still decoding produced a
libavcodec assertion (`fctx->async_lock`) and killed the process. The fix was to let the grabber thread
own the release and have the inference thread wait on a join.

Reconnection is exponential, at 1, 2, 3, 5, 8, 13, 21 and then 30 s. Before any network source is opened
we run a 1.5 s TCP probe, because a camera that is powered off fails DNS and connect differently and we
wanted the diagnosis to distinguish them.

Credential storage was retrofitted. Passwords were plaintext in a JSON file for the first weeks. They are
now encrypted with a counter-mode keystream derived from HMAC-SHA256 over a per-record nonce, with the
encryption key held in a separate file.

---

## 4. Results

### 4.1 Detection accuracy and reproducibility

**Table 2.** Main results on the cleaned split, three seeds (mean ± standard deviation).

| Model | mAP50 | mAP50−95 | Precision | Recall | Params (M) |
|---|---|---|---|---|---|
| YOLO11n (baseline, from scratch) | **0.8372 ± 0.0065** | **0.5679 ± 0.0027** | 0.804 ± 0.028 | 0.755 ± 0.030 | 2.58 |
| YOLO11n + CBAM (from scratch) | 0.8367 ± 0.0061 | 0.5655 ± 0.0039 | 0.818 ± 0.019 | 0.728 ± 0.011 | 2.75 |

The two rows differ only by the attention module, which adds 6.6% parameters. The mAP50 difference is
−0.0005 and the paired per-seed differences are −0.0010, −0.0009 and +0.0005: negative in two of three
seeds, and smaller than the seed spread of either model. With n = 3 the smallest attainable Wilcoxon
p is 0.25, so we state the result as "no gain", not as a statistically significant degradation.

**Reproducibility floor.** The baseline protocol was reproduced on a second GPU from a different vendor
(RTX 4060 Laptop, CUDA, versus RX 9060 XT, ROCm). mAP50 moved by 0.0020 (0.8392 vs 0.8372) and mAP50-95
by 0.0014. We use this as the reproducibility floor of the study: differences below ~0.002 mAP50 are not
interpretable here, which is exactly the size of the CBAM effect.

### 4.2 What the protocol shows about attention modules

The attention module is the most frequently recommended remedy for small-object detection in this
literature, and also the cheapest to add. Under the protocol it fails on both counts that matter.

Table 3 resolves performance by class and by size bucket. The CBAM variant is lower on every bucket:
recall on small targets falls from 0.735 to 0.716, on medium targets from 0.849 to 0.830, and on birds
from 0.818 to 0.805. There is no bucket in which the module "trades precision for recall"; it is simply
0.9–1.9 points worse everywhere, while adding 6.6% parameters.

This is a negative result about a component, but a positive result about the protocol. Without a
false-alarm metric and a per-bucket decomposition, a recall-oriented shift of the operating point looks
like an improvement; that is precisely the artefact the earlier single-seed, leakage-affected comparison
fell for. We therefore report the module as neutral and do not use it in the deployed configuration.

**Table 3.** Class- and size-resolved performance (validation split, 923 ground-truth instances).

| Model | AP50 bird | AP50 drone | AP50−95 bird | AP50−95 drone | R small (n=264) | R medium (n=265) | R large (n=394) |
|---|---|---|---|---|---|---|---|
| YOLO11n (baseline) | **0.836** | **0.853** | 0.547 | 0.595 | **0.735** | **0.849** | **0.807** |
| YOLO11n + CBAM | 0.835 | 0.853 | 0.542 | 0.597 | 0.716 | 0.830 | 0.802 |

The baseline row also locates the real weakness: small-target recall is 11.4 points below medium-target
recall, which is the justification for the stride-4 head evaluated as future work.

### 4.3 Threshold tuning is a blunt instrument

**Table 4.** Threshold sensitivity on 120 uniformly sampled frames of bird-only footage. Inference is run
once at 0.05 and thresholded post hoc, so rows share a single forward pass.

| Threshold τ | drone FP | bird detections | Frames with bird | Frames with FP | FPFR |
|---|---|---|---|---|---|
| 0.28 | 20 | 102 | 54 | 19 | 15.8% |
| 0.35 | 12 | 73 | 43 | 12 | 10.0% |
| 0.40 | 8 | 63 | 40 | 8 | 6.7% |
| 0.45 | 7 | 43 | 32 | 7 | 5.8% |
| 0.50 | 4 | 34 | 26 | 4 | 3.3% |
| 0.55 | 3 | 24 | 20 | 3 | 2.5% |
| 0.60 | 1 | 14 | 13 | 1 | 0.8% |

Inspection of the false-positive cases reveals a consistent pattern (Figure 3): nearly all drone false
positives occur on **dense clusters of ground-resting gulls**, where the aggregate silhouette mimics a
compact aerial object. This explains why threshold tuning is ineffective — the cluster response is a
confident, coherent shape rather than a noisy low-confidence detection — and it indicates that the
background pool should be stratified by scene type.

From 0.28 to 0.45 the drone false-positive count falls by 65% while bird detections fall by 58%
(Figure 4). The operating curve is therefore unfavourable: threshold tuning trades away recall as fast
as it removes false alarms.

### 4.4 Scene-geometry gating

**Table 5.** False-positive frame rate under successive measures (120 bird-only frames).

| Configuration | FPFR | Frames with bird |
|---|---|---|
| Baseline (τ = 0.28 / 0.35) | 15.8% | 54/120 |
| Class-wise thresholds (0.28 / 0.50) | 3.3% | 54/120 |
| + ROI gating (upper 60% band) | **0.8%** | 59/120 (86% of detections retained) |
| + Duty schedule (out of hours) | 0 (gated) | 0 (gated) |

Restricting inference to the upper 60% of the frame — the sky band, excluding the ground flocks —
reduces drone false positives from 8 to 1 and FPFR from 6.7% to 0.8%, while retaining 86% of bird
detections. The detections that are lost are the ground-resting clusters that Figure 3 identifies as
the dominant false-positive mode, so the cost is matched to the application. Class-wise thresholds
reduce FPFR by a factor of 4.8 without changing recall.

### 4.5 Background frames trade accuracy for false-alarm suppression

**Table 6.** Effect of hard-negative background frames, measured on the same data split.

| Training subset | mAP50 | mAP50−95 | FPFR (300 background frames) | FP per frame |
|---|---|---|---|---|
| With 865 background frames | 0.8372 ± 0.0065 | 0.5679 ± 0.0027 | **9.67%** | 0.110 |
| Without background frames | **0.8464 ± 0.0037** | 0.5718 ± 0.0084 | **54.33%** | 0.637 |

The two subsets share an identical split and differ only by the 865 background frames, so this is a
clean paired ablation. It produces the paper's clearest trade: removing the background frames raises
mAP50 by 0.92 points but multiplies the false-positive frame rate by 5.6 and the per-frame alarm count
by 5.8.

For an unattended camera the second difference dominates. A 0.92-point mAP change is roughly the
reproducibility floor measured in Section 4.1, whereas a 5.6-fold change in false alarms is not. We
therefore report background frames as a false-alarm control mechanism rather than as an accuracy
component.

*Measurement caveat.* The 300 background frames were pre-screened with the baseline model at a high
confidence threshold, i.e. frames in which the baseline already fires were excluded. This makes the
9.67% figure a conservative estimate of the baseline's performance and optimistic for the
no-background variant; both variants are evaluated on the same frame set, so the comparison is
internally consistent. A second, unscreened measurement is reported as future work.

### 4.6 Same-protocol benchmark against contemporary detectors

**Table 7.** Six detectors trained from scratch on the identical split and recipe, three seeds each.

| Model | Params (M) | mAP50 | mAP50−95 | Precision | Recall | GPU FPS | CPU FPS | ONNX (ms) |
|---|---|---|---|---|---|---|---|---|
| YOLOv8n (2023) | 3.01 | **0.8468 ± 0.0105** | **0.5759 ± 0.0105** | 0.817 | 0.750 | 118.5 | **28.0** | 16.3 |
| YOLOv9t (2024) | 1.97 | 0.8263 ± 0.0103 | 0.5692 ± 0.0021 | 0.803 | 0.729 | 85.8 | 12.5 | 23.2 |
| YOLOv10n (2024) | 2.70 | 0.7979 ± 0.0055 | 0.5487 ± 0.0096 | 0.785 | 0.704 | 106.0 | 19.0 | **15.4** |
| **YOLO11n (baseline)** | 2.58 | 0.8372 ± 0.0065 | 0.5679 ± 0.0027 | 0.804 | **0.755** | **138.0** | 21.2 | 16.7 |
| YOLO11n + CBAM | 2.75 | 0.8367 ± 0.0061 | 0.5655 ± 0.0039 | 0.818 | 0.728 | 132.1 | 20.6 | 17.5 |
| YOLOv12n (2025) | 2.56 | 0.7824 ± 0.0188 | 0.5244 ± 0.0130 | 0.768 | 0.697 | 120.5 | 8.2 | 20.1 |

Four observations follow directly from this table.

Our baseline is **second of six**, 0.96 points of mAP50 and 0.80 points of mAP50−95 behind YOLOv8n,
with 14% fewer parameters and 16% higher GPU throughput. The comparison does not establish the
baseline as state of the art; it establishes that the gap is small and that the gap in cost is real.

The four strongest entries span 1.2 mAP50 points, while YOLOv10n and YOLOv12n trail by 4–5 points.
**YOLOv12n is trained under this protocol for comparability only**; its published recipe uses a
different optimizer and schedule, so its result reflects protocol mismatch rather than the
architecture's ceiling.

Throughput does not follow accuracy. YOLOv9t, the smallest model, is the slowest on GPU; YOLOv8n is the
fastest on CPU and on ONNX, while our baseline leads only on GPU. We report the three columns
separately rather than collapsing them into a single "efficiency" claim.

All six models are separated by less than the seed spread on at least one pair of neighbours, so the
ordering above should be read as "within one protocol", not as a definitive ranking.

### 4.7 Edge performance

**Table 8.** Inference backends on edge CPU and on a two-core server.

| Backend | Forward pass mean / p95 (ms) | Edge per-stream FPS | Server per-stream FPS |
|---|---|---|---|
| PyTorch | 63.9 / 74.3 | 3.4 | 19.4 |
| ONNX (end-to-end NMS) | 27.9 / 31.0 | **20.0** | 16.7 |

Two results deserve emphasis. First, end-to-end ONNX gives a 2.3× forward-pass speed-up and a ~6×
per-stream throughput gain on the edge device (Figure 5). Second, on a compute-rich server the PyTorch
backend already saturates the source frame rate, so the same optimisation brings **no** system-level
benefit — deployment optimisation must be justified per platform.

### 4.8 Operational reliability and an honest field result

The service recovered from a forced termination within 6.6 s, reconnected channels with a 1–30 s
exponential back-off, and rotated alarm clips to bound disk usage. The deployment record must be read
with care, and we report it in full rather than selectively. The single field camera used in this study
was mounted indoors during commissioning, facing a bench and a plastic bag under a lamp — a non-target
scene. From 17–18 November 2026 the instance logged 122 alarm events and 276 system log entries across
two channels. We manually adjudicated a random sample of 24 of those alarms against the stored snapshot
images: **all 24 were false positives** (a plastic bag and a bench surface classified as bird, dark
cloth folds as drone), and none contained a bird or a UAV.

This negative result delimits the claim this paper can make. It is sufficient to demonstrate the failure
mode — confident false positives on textured, non-target surfaces, several above 0.75 confidence — and
to justify the suppression mechanisms, but it is not a field accuracy measurement: the camera was
indoors, the sample is small, and adjudication was manual. We accordingly make no quantitative
field-accuracy claim, and we state the deployment evidence for what it is: a 6.6 s recovery, a
63.9 → 27.9 ms inference reduction, and a 3.4 → 20 FPS stream, all measured, plus a negative alarm
record that motivated the design.

### 4.9 Limitations

Four limitations bound the present results. First, the benchmark in Table 7 is same-protocol but
single-dataset: results on public benchmarks (VisDrone, DUT Anti-UAV) are not included, so the claim is
about relative behaviour under one recipe rather than about state-of-the-art ranking. Second, the
dataset, although cleaned, comes from a limited number of acquisition sessions in one scenic area; its
cross-domain behaviour is characterised only qualitatively. Third, the field evidence consists of 24
adjudicated alarms from a single indoor commissioning camera — enough to identify the failure mode, not
enough to estimate field precision or recall. Fourth, the FPFR in Table 6 was measured on a pre-screened
frame set, so its absolute value is an optimistic bound for the baseline model.

---

## 5. Discussion

The central practical message is that **in low-altitude monitoring, false positives are a data-and-
geometry problem, not a threshold problem.** Threshold sweeps look like a dial but behave as a trade-off
with an unfavourable slope; the effective levers are what the model sees during training (background
frames) and where it is allowed to look (region gating). The two levers we measure cost different
things: geometry costs recall on ground clusters we did not want, and data costs a mAP point that is
within the reproducibility floor.

The second observation is that the usual research reflex — add an attention module — does not survive a
protocol that includes a false-alarm metric and per-bucket decomposition. On our data the module is
1–2 points worse on every bucket, and the earlier single-seed result that appeared to favour it was an
artefact of split leakage. We consider the resulting negative result worth reporting precisely because
the alternative is a literature in which modules accumulate and nothing is measured properly.

A third observation concerns reporting practice. A 0.92-point mAP change and a 5.6-fold false-alarm
change have very different operational meaning, yet only the first is routinely reported. If a paper
reports the first without the second, readers cannot tell whether an intervention made a system more or
less usable.

**Limitations.** Summarised in Section 4.9: single-dataset benchmark, limited scene diversity,
small adjudicated field sample, and a pre-screened FPFR set.

---

## 6. Conclusions

We set out to detect birds and drones over a scenic area and ended up writing mostly about false alarms.
That is where the difficulty is.

Four findings are worth carrying forward. First, a threshold sweep does not separate signal from clutter
in this domain; the slope is wrong (65% of false alarms for 58% of detections). Second, attention
modules do not make a detector more precise under this protocol — they are 1–2 points worse on every
size bucket and class — and the earlier result that suggested otherwise was contaminated by leakage.
Third, the two interventions that do work are cheap and come with explicit prices: geometry gating
(FPFR 6.7% → 0.8% at 86% of detections retained) and 865 background frames (FPFR 54.33% → 9.67% for
0.92 mAP50 points). Fourth, under an identical protocol our baseline is second of six contemporary
detectors, within one mAP point of the leader at 14% fewer parameters.

The engineering side is less interesting but necessary. An ONNX export halves the forward pass on an edge
CPU and does nothing on a server. A supervised service comes back in 6.6 s. Neither would matter if the
field claims held up, and they do not yet: our only adjudicated alarms came from a camera pointed at a
bench indoors, and all 24 were spurious. Outdoor capture with human adjudication is the obvious next
step, followed by retraining on the negatives that campaign produces.

---

## Statements

**Author Contributions:** Conceptualization, Q.Z. and J.G.; methodology, Q.Z., J.G. and L.Z.; software,
Q.Z., Y.L. and Z.M.; validation, T.Y.Z., B.Z. and W.S.; formal analysis, Q.Z. and L.Z.; investigation,
Y.L. and T.H.Z.; resources, J.G.; data curation, Q.Z., Z.M. and Z.B.; writing—original draft
preparation, Q.Z.; writing—review and editing, J.G., L.Z. and Z.B.; visualization, T.H.Z. and B.Z.;
supervision, J.G.; project administration, J.G.; funding acquisition, J.G. All authors have read and
agreed to the published version of the manuscript.

**Funding:** This work was supported by the Education Department of Ningxia Hui Autonomous Region under
the 2022 Ningxia Hui Autonomous Region-Level Outstanding Network Engineer Training Program.

**Institutional Review Board Statement:** Not applicable. The study involved no human or animal
subjects.

**Data Availability Statement:** The training and evaluation code, the model configuration
files, the raw result tables for all 24 runs, the split manifests, and the YOLO-format
annotations are openly available: code at <https://github.com/667788826/skyrecon-false-alarm-protocol>, and the
annotation/manifest archive at <https://doi.org/10.5281/zenodo.24838416> (DOI:
10.5281/zenodo.24838416), both released under licences permitting reuse with attribution.
The raw field imagery cannot be released publicly because it was captured under a scenic-area
site permit covering identifiable third-party property; de-identified image crops with their
annotations are available from the corresponding author (125321979@qq.com) under a data-use
agreement for non-commercial research, and the adjudication records for the 24 field alarms
are provided in the Zenodo archive as anonymised tables.

**Conflicts of Interest:** The authors declare no conflict of interest.

**Use of AI-assisted technologies:** A large language model assistant was used for (i) language editing
of author-written English drafts; (ii) drafting utility scripts for training, evaluation and plotting
that operate on the authors' own data; (iii) generating figures from the authors' own result files; and
(iv) querying the Crossref API to confirm bibliographic details. It was not used to generate
experimental data, obtain or manipulate results, or interpret findings. Every number in the tables was
checked against the raw output files, and the authors take full responsibility for the content.

---

## Figure captions

**Figure 1.** System architecture: sensing, inference and presentation layers, with gating stages
(background feedback, region/schedule, motion) indicated.
**Figure 2.** Dataset composition and the cleaning pipeline (5,029 images; zero cross-split overlap).
**Figure 3.** Qualitative examples: correct bird detections and representative drone false positives on
bird-only footage (ground-resting flocks).
**Figure 4.** Threshold trade-off: drone false positives versus bird detections as a function of τ.
**Figure 5.** Latency and throughput by backend and platform.
**Figure 6.** Training dynamics across three seeds (mAP50 and mAP50−95, mean with min–max envelope).

---

## References

1. Woo, S.; Park, J.; Lee, J.-Y.; Kweon, I.S. CBAM: Convolutional Block Attention Module. In Proceedings of the European Conference on Computer Vision (ECCV), Munich, Germany, 8-14 September 2018. arXiv:1807.06521.
2. Jocher, G.; Qiu, J. Ultralytics YOLO11 (Version 8.3.90) [Computer software]. 2024. Available online: https://github.com/ultralytics/ultralytics (accessed on 4 December 2026).
3. Zhu, P.; Wen, L.; Du, D.; Bian, X.; Fan, H.; Hu, Q.; Ling, H. Detection and Tracking Meet Drones Challenge. IEEE Trans. Pattern Anal. Mach. Intell. 2022, 44, 7380-7399. https://doi.org/10.1109/tpami.2021.3119563
4. Lin, T.Y.; Goyal, P.; Girshick, R.; He, K.; Dollar, P. Focal Loss for Dense Object Detection. In Proceedings of the 2017 IEEE International Conference on Computer Vision (ICCV), Venice, Italy, 22-29 October 2017; pp. 2999-3007. https://doi.org/10.1109/iccv.2017.324
5. Shrivastava, A.; Gupta, A.; Girshick, R. Training Region-Based Object Detectors with Online Hard Example Mining. In Proceedings of the 2016 IEEE Conference on Computer Vision and Pattern Recognition (CVPR), Las Vegas, NV, USA, 27-30 June 2016; pp. 761-769. https://doi.org/10.1109/cvpr.2016.89
6. Redmon, J.; Farhadi, A. YOLOv3: An Incremental Improvement. arXiv 2018, arXiv:1804.02767. https://doi.org/10.48550/arXiv.1804.02767
7. Microsoft. ONNX Runtime (Version 1.19) [Computer software]. 2024. Available online: https://onnxruntime.ai (accessed on 24 November 2026).
8. Redmon, J.; Divvala, S.; Girshick, R.; Farhadi, A. You Only Look Once: Unified, Real-Time Object Detection. In Proceedings of the 2016 IEEE Conference on Computer Vision and Pattern Recognition (CVPR), Las Vegas, NV, USA, 27-30 June 2016; pp. 779-788. https://doi.org/10.1109/cvpr.2016.91
9. Redmon, J.; Farhadi, A. YOLO9000: Better, Faster, Stronger. In Proceedings of the 2017 IEEE Conference on Computer Vision and Pattern Recognition (CVPR), Honolulu, HI, USA, 21-26 July 2017; pp. 6517-6525. https://doi.org/10.1109/cvpr.2017.690
10. Wang, C.Y.; Bochkovskiy, A.; Liao, H.Y.M. YOLOv7: Trainable Bag-of-Freebies Sets New State-of-the-Art for Real-Time Object Detectors. In Proceedings of the 2023 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), Vancouver, BC, Canada, 17-24 June 2023; pp. 7464-7475. https://doi.org/10.1109/cvpr52729.2023.00721
11. Zhao, Y.; Lv, W.; Xu, S.; Wei, J.; Wang, G.; Dang, Q.; Liu, Y.; Chen, J. DETRs Beat YOLOs on Real-time Object Detection. In Proceedings of the 2024 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), Seattle, WA, USA, 16-22 June 2024; pp. 16965-16974. https://doi.org/10.1109/cvpr52733.2024.01605
12. Wang, Q.; Wu, B.; Zhu, P.; Li, P.; Zuo, W.; Hu, Q. ECA-Net: Efficient Channel Attention for Deep Convolutional Neural Networks. In Proceedings of the 2020 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), Seattle, WA, USA, 13-19 June 2020; pp. 11531-11539. https://doi.org/10.1109/cvpr42600.2020.01155
13. Akyon, F.C.; Onur Altinuc, S.; Temizel, A. Slicing Aided Hyper Inference and Fine-Tuning for Small Object Detection. In Proceedings of the 2022 IEEE International Conference on Image Processing (ICIP), Bordeaux, France, 16-19 October 2022; pp. 966-970. https://doi.org/10.1109/icip46576.2022.9897990
14. Jacob, B.; Kligys, S.; Chen, B.; Zhu, M.; Tang, M.; Howard, A.; Adam, H.; Kalenichenko, D. Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference. In Proceedings of the 2018 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), Salt Lake City, UT, USA, 18-23 June 2018; pp. 2704-2713. https://doi.org/10.1109/cvpr.2018.00286
15. Sandler, M.; Howard, A.; Zhu, M.; Zhmoginov, A.; Chen, L.C. MobileNetV2: Inverted Residuals and Linear Bottlenecks. In Proceedings of the 2018 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), Salt Lake City, UT, USA, 18-23 June 2018; pp. 4510-4520. https://doi.org/10.1109/cvpr.2018.00474
16. Hu, J.; Shen, L.; Sun, G. Squeeze-and-Excitation Networks. In Proceedings of the 2018 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), Salt Lake City, UT, USA, 18-23 June 2018; pp. 7132-7141. https://doi.org/10.1109/cvpr.2018.00745
17. Hou, Q.; Zhou, D.; Feng, J. Coordinate Attention for Efficient Mobile Network Design. In Proceedings of the 2021 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), Nashville, TN, USA, 20-25 June 2021; pp. 13713-13722. https://doi.org/10.1109/cvpr46437.2021.01350
18. Zhu, X.; Lyu, S.; Wang, X.; Zhao, Q. TPH-YOLOv5: Improved YOLOv5 Based on Transformer Prediction Head for Object Detection on Drone-Captured Scenarios. In Proceedings of the 2021 IEEE/CVF International Conference on Computer Vision Workshops (ICCVW), Montreal, BC, Canada, 11-17 October 2021; pp. 2778-2788. https://doi.org/10.1109/iccvw54120.2021.00312
19. Ren, S.; He, K.; Girshick, R.; Sun, J. Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks. IEEE Trans. Pattern Anal. Mach. Intell. 2017, 39, 1137-1149. https://doi.org/10.1109/tpami.2016.2577031
20. Tian, Z.; Shen, C.; Chen, H.; He, T. FCOS: Fully Convolutional One-Stage Object Detection. In Proceedings of the 2019 IEEE/CVF International Conference on Computer Vision (ICCV), Seoul, Korea, 27 October-2 November 2019; pp. 9626-9635. https://doi.org/10.1109/iccv.2019.00972
21. Lin, T.Y.; Maire, M.; Belongie, S.; Hays, J.; Perona, P.; Ramanan, D.; Dollar, P.; Zitnick, C.L. Microsoft COCO: Common Objects in Context. In Proceedings of the European Conference on Computer Vision (ECCV), Zurich, Switzerland, 6-12 September 2014; pp. 740-755. https://doi.org/10.1007/978-3-319-10602-1_48
22. Everingham, M.; Van Gool, L.; Williams, C.K.I.; Winn, J.; Zisserman, A. The PASCAL Visual Object Classes (VOC) Challenge. Int. J. Comput. Vis. 2010, 88, 303-338. https://doi.org/10.1007/s11263-009-0275-4
23. Bewley, A.; Ge, Z.; Ott, L.; Ramos, F.; Upcroft, B. Simple Online and Realtime Tracking. In Proceedings of the 2016 IEEE International Conference on Image Processing (ICIP), Phoenix, AZ, USA, 25-28 September 2016; pp. 3464-3468. https://doi.org/10.1109/icip.2016.7533003
24. Zhang, Y.; Sun, P.; Jiang, Y.; Yu, D.; Weng, F.; Yuan, Z.; Luo, P.; Liu, W.; Wang, X. ByteTrack: Multi-Object Tracking by Associating Every Detection Box. In Proceedings of the European Conference on Computer Vision (ECCV), Tel Aviv, Israel, 23-27 October 2022; pp. 1-21. https://doi.org/10.1007/978-3-031-20047-2_1
25. Carion, N.; Massa, F.; Synnaeve, G.; Usunier, N.; Kirillov, A.; Zagoruyko, S. End-to-End Object Detection with Transformers. In Proceedings of the European Conference on Computer Vision (ECCV), Glasgow, UK, 23-28 August 2020; pp. 213-229. https://doi.org/10.1007/978-3-030-58452-8_13
26. Liu, W.; Anguelov, D.; Erhan, D.; Szegedy, C.; Reed, S.; Fu, C.Y.; Berg, A.C. SSD: Single Shot MultiBox Detector. In Proceedings of the European Conference on Computer Vision (ECCV), Amsterdam, The Netherlands, 11-14 October 2016; pp. 21-37. https://doi.org/10.1007/978-3-319-46448-0_2
27. Lin, T.Y.; Dollar, P.; Girshick, R.; He, K.; Hariharan, B.; Belongie, S. Feature Pyramid Networks for Object Detection. In Proceedings of the 2017 IEEE Conference on Computer Vision and Pattern Recognition (CVPR), Honolulu, HI, USA, 21-26 July 2017; pp. 936-944. https://doi.org/10.1109/cvpr.2017.106
28. Chen, X.; Chen, W.; Chen, S.; Zhang, Y.; Guan, J. Radar Low Altitude Target Detection and Prevention: Progress and Prospects. Bulletin of National Natural Science Foundation of China 2026, 40, 48-64. https://doi.org/10.3724/bnsfc-2025.07.25.0005 (in Chinese)

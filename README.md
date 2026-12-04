# SkyRecon — False-Alarm-Centric Evaluation Protocol for Low-Altitude Bird and UAV Detection

Reference implementation, evaluation scripts and result tables for the manuscript
**"A False-Alarm-Centric Evaluation Protocol for Low-Altitude Bird and UAV Detection"**.

This repository contains **code and result tables only**. The annotation archive is deposited
separately on Zenodo (see *Data* below); the raw field imagery cannot be released publicly
because it was captured under a scenic-area site permit that covers identifiable third-party
property.

---

## What is here

```
tools/                  evaluation and experiment scripts
  run_matrix.py           train/evaluate a model matrix (3 seeds per configuration)
  auto_eval_all.py        one-shot evaluation: background-frame picking, FPFR,
                          per-class / per-size recall, optional cross-domain test
  eval_per_class_size.py  per-class AP and per-size recall against a YOLO split
  make_compare_table.py   build the same-protocol comparison table from matrix_results.csv
  bench_latency.py        GPU / CPU / ONNX latency, median of 100 forward passes
  find_data.py            locate a data.yaml in a packaged training directory
  fix_data_yaml.py        rewrite absolute paths inside data.yaml for a new machine
  check_manuscript.py     verify every number in the manuscript against the result CSVs
  export_onnx.py          export a trained checkpoint to ONNX
  baseline_benchmark.py   single-checkpoint benchmark helper

cfg/                    model configuration files
  yolo11.yaml             baseline YOLO11
  yolo11-CBAM.yaml        YOLO11 with CBAM attention
  yolo11-P2.yaml          YOLO11 with an extra stride-4 detection head

results/                raw result tables (all numbers in the paper trace back to these)
  matrix_results.csv           24 runs: 6 models x {v4, v4_nobg} x 3 seeds
  eval_bg.csv                  false-positive frame rate (FPFR) on 300 background frames
  eval_val_fixed.csv           per-class AP50 / AP50-95 and per-size recall
  latency.csv                  GPU / CPU / ONNX latency per checkpoint

docs/
  Manuscript_v2_20261205.md    the manuscript source (Markdown)
```

---

## Protocol in one paragraph

All models are trained **from scratch** on the same cleaned split with the same recipe
(640 px, 100 epochs, batch 16, AMP, AdamW, three seeds). Besides mAP50 and mAP50-95 the
protocol requires the **false-positive frame rate (FPFR)** — the fraction of background-only
frames in which at least one detection appears — plus alarms per hundred frames and the full
threshold–false-alarm–recall curve. Every number in the published tables is reproduced by
`check_manuscript.py` from `results/*.csv`.

---

## Reproducing the tables

```bash
# same-protocol comparison table (Table 7)
python tools/make_compare_table.py --csv results/matrix_results.csv --out Table7 --dataset v4

# verify the manuscript numbers against the result tables
python tools/check_manuscript.py --md docs/Manuscript_v2_20261205.md \
    --matrix results/matrix_results.csv --bg results/eval_bg.csv \
    --val results/eval_val_fixed.csv --lat results/latency.csv \
    --manifest /path/to/manifest.csv
```

Expected output of the second command: 47 numeric checks pass, 0 missing, 0 banned legacy values.

---

## Training a configuration

```bash
python tools/run_matrix.py --run --only v4 --model yolo11n --seeds 0 1 2 \
    --imgsz 640 --epochs 100 --batch 16 --device 0 --workers 4 --cache disk
```

`--model` accepts `yolo11n`, `cbam`, `p2`, `yolov8n`, `yolov9t`, `yolov10n`, `yolov12n`.
Completed runs are appended to `experiments/matrix_results.csv`, so re-running the same
command resumes instead of repeating work.

---

## Data

- **Annotations, split manifests and dataset card**: Zenodo, DOI
  [`10.5281/zenodo.24838416`](https://doi.org/10.5281/zenodo.24838416).
- **Raw imagery**: not publicly releasable (site permit; third-party property). De-identified
  crops and their annotations are available from the corresponding author under a data-use
  agreement for non-commercial research.
- **Field alarm adjudication records** (24 events): anonymised tables in the Zenodo archive.

---

## Hardware used for the reported numbers

| Item | Value |
|---|---|
| GPU | AMD Radeon RX 9060 XT, 8 GB, ROCm 7.2.1, PyTorch 2.9.1 |
| CPU | AMD Ryzen 5 9600X (6C/12T) |
| Cross-hardware check | NVIDIA RTX 4060 Laptop, CUDA, PyTorch 2.1.0 |
| Training time | 39.4 h for the full 24-run matrix |

---

## Citation

```
@article{zhang2026falsealarm,
  title   = {A False-Alarm-Centric Evaluation Protocol for Low-Altitude Bird and UAV Detection},
  author  = {Zhang, Qichen and Gu, Jia and Zhu, Lina and Lin, Yangli and Mai, Zhiyan and
             Zhu, Tongyue and Zhao, Bintao and Su, Wenzheng and Zhao, Tinghao and Bai, Zhuangzhuang},
  year    = {2026},
  note    = {Manuscript submitted for publication}
}
```

## License

Code: MIT (see `LICENSE`). Result tables and annotations: CC BY 4.0.

# -*- coding: utf-8 -*-
"""P1-2 工具链: 导出 ONNX -> INT8 动态量化 -> 同集基准对比

用法:
    python tools/export_onnx.py --export                 # 导出 best.onnx
    python tools/export_onnx.py --quantize               # 生成 best.int8.onnx
    python tools/export_onnx.py --bench --frames 60      # PT vs ONNX vs INT8 对比
    python tools/export_onnx.py --all                    # 三步全跑

结论写 experiments/onnx_bench.csv（论文"部署优化"章节可直接引用）。
注意: 量化掉点 > 1% mAP 时不要上线，按方案保留 PT 后端。
"""
import argparse
import csv
import os
import sys
import time

import cv2

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
import Config  # noqa: E402

PT = os.path.join(BASE, Config.model_path)
ONNX = os.path.join(BASE, os.path.splitext(Config.model_path)[0] + '.onnx')
INT8 = os.path.join(BASE, os.path.splitext(Config.model_path)[0] + '.int8.onnx')
VIDEO = os.path.join(BASE, 'save', 'bird_test.mp4')
REPORT = os.path.join(BASE, 'experiments', 'onnx_bench.csv')


def do_export():
    from ultralytics import YOLO
    m = YOLO(PT, task='detect')
    print('[export] 导出 ONNX, imgsz=%s ...' % getattr(Config, 'infer_imgsz', 640))
    out = m.export(format='onnx', imgsz=getattr(Config, 'infer_imgsz', 640),
                   opset=12, simplify=True, dynamic=False)
    print('[export] 完成:', out)
    return out


def do_quantize():
    if not os.path.exists(ONNX):
        print('[quant] 缺少 %s，先执行 --export' % ONNX)
        return None
    from onnxruntime.quantization import quantize_dynamic, QuantType
    print('[quant] 动态量化 INT8 ...')
    quantize_dynamic(ONNX, INT8, weight_type=QuantType.QInt8)
    print('[quant] 完成: %s (%.1f MB)' % (INT8, os.path.getsize(INT8) / 1048576))
    return INT8


def _frames(n):
    cap = cv2.VideoCapture(VIDEO)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    idxs = [int(i * total / n) for i in range(n)] if total else list(range(n))
    out = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        if ok:
            out.append(f)
    cap.release()
    return out


def _bench_pt(frames, imgsz):
    from ultralytics import YOLO
    import numpy as np
    m = YOLO(PT, task='detect')
    lat, dets = [], 0
    for f in frames:
        t0 = time.time()
        r = m(f, conf=Config.class_conf.get(0, 0.28), iou=Config.iou_thresh,
              imgsz=imgsz, verbose=False, max_det=100)[0]
        lat.append((time.time() - t0) * 1000)
        dets += len(r.boxes)
    return np.mean(lat), np.percentile(lat, 95), dets


def _bench_onnx(path, frames, imgsz):
    import numpy as np
    import onnxruntime as ort
    sess = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
    inp = sess.get_inputs()[0]
    name = inp.name
    lat, dets = [], 0
    for f in frames:
        img = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (imgsz, imgsz))
        x = img.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        t0 = time.time()
        out = sess.run(None, {name: x})
        lat.append((time.time() - t0) * 1000)
        try:
            arr = out[0]
            if arr.ndim == 3:      # (1, 84, 8400) -> 计数
                dets += int((arr[0][4:].max(axis=0) > Config.class_conf.get(0, 0.28)).sum())
        except Exception:
            pass
    return np.mean(lat), np.percentile(lat, 95), dets


def do_bench(n):
    frames = _frames(n)
    if not frames:
        print('[bench] 找不到测试帧 (%s)' % VIDEO)
        return 1
    imgsz = int(getattr(Config, 'infer_imgsz', 640))
    print('[bench] %d 帧 @ imgsz=%d' % (len(frames), imgsz))
    rows = []
    mean, p95, d = _bench_pt(frames, imgsz)
    rows.append(('PyTorch', len(frames), round(mean, 1), round(p95, 1), d))
    print('  PyTorch : mean %.1f ms  p95 %.1f ms  检出 %d' % (mean, p95, d))
    if os.path.exists(ONNX):
        mean, p95, d = _bench_onnx(ONNX, frames, imgsz)
        rows.append(('ONNX-FP32', len(frames), round(mean, 1), round(p95, 1), d))
        print('  ONNX    : mean %.1f ms  p95 %.1f ms' % (mean, p95))
    if os.path.exists(INT8):
        mean, p95, d = _bench_onnx(INT8, frames, imgsz)
        rows.append(('ONNX-INT8', len(frames), round(mean, 1), round(p95, 1), d))
        print('  INT8    : mean %.1f ms  p95 %.1f ms' % (mean, p95))
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    new = not os.path.exists(REPORT)
    with open(REPORT, 'a', encoding='utf-8-sig' if new else 'utf-8', newline='') as f:
        w = csv.writer(f)
        if new:
            w.writerow(['backend', 'frames', 'mean_ms', 'p95_ms', 'dets'])
        w.writerows(rows)
    print('[bench] 已写入', REPORT)
    return 0


def main():
    ap = argparse.ArgumentParser(description='ONNX 导出 / INT8 量化 / 基准对比')
    ap.add_argument('--export', action='store_true')
    ap.add_argument('--quantize', action='store_true')
    ap.add_argument('--bench', action='store_true')
    ap.add_argument('--frames', type=int, default=60)
    ap.add_argument('--all', action='store_true')
    a = ap.parse_args()
    if a.all:
        a.export = a.quantize = a.bench = True
    if a.export:
        do_export()
    if a.quantize:
        do_quantize()
    if a.bench:
        return do_bench(max(10, a.frames))
    if not any((a.export, a.quantize, a.bench)):
        ap.print_help()
    return 0


if __name__ == '__main__':
    sys.exit(main())

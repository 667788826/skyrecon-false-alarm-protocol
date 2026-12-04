# -*- coding: utf-8 -*-
"""测量推理延迟：GPU / CPU / ONNX 三档（Table 3 最后三列）

用法:
  python tools/bench_latency.py --weights runs/matrix/v4_yolo11n_s0/weights/best.pt
  python tools/bench_latency.py --weights runs/matrix/*/weights/best.pt --skip-onnx
  python tools/bench_latency.py --weights ... --imgsz 640 --iters 100

输出: 控制台表 + latency.csv
"""
import argparse
import csv
import glob
import io
import os
import statistics as st
import time

import sys

# 优先使用本代码包内的 ultralytics（避免被 site-packages 的旧版覆盖）
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.isdir(os.path.join(_ROOT, 'ultralytics')):
    sys.path.insert(0, _ROOT)

import numpy as np
import torch


def measure(torch_model, dev, imgsz, iters, warmup=10):
    x = torch.zeros(1, 3, imgsz, imgsz, device=dev)
    torch_model.eval().to(dev)
    with torch.no_grad():
        for _ in range(warmup):
            torch_model(x)
        if dev.type == 'cuda':
            torch.cuda.synchronize()
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter()
            torch_model(x)
            if dev.type == 'cuda':
                torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000)
    return st.median(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', nargs='+', required=True)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--iters', type=int, default=100)
    ap.add_argument('--skip-onnx', action='store_true')
    ap.add_argument('--out', default='latency.csv')
    a = ap.parse_args()

    from ultralytics import YOLO

    paths = []
    for w in a.weights:
        paths.extend(sorted(glob.glob(w)) if any(c in w for c in '*?') else [w])

    rows = []
    for p in paths:
        parent = os.path.dirname(os.path.abspath(p))
        name = os.path.basename(parent if os.path.basename(parent) != 'weights'
                                else os.path.dirname(parent))
        print('=' * 60)
        print('测量:', name, flush=True)
        rec = {'weights': name, 'imgsz': a.imgsz}
        m = YOLO(p)
        net = m.model

        # CPU
        try:
            cpu_ms = measure(net, torch.device('cpu'), a.imgsz, a.iters)
            rec['cpu_ms'] = round(cpu_ms, 2)
            rec['cpu_fps'] = round(1000 / cpu_ms, 1)
            print('  CPU : %.2f ms → %.1f FPS' % (cpu_ms, 1000 / cpu_ms))
        except Exception as e:
            rec['cpu_ms'] = ''
            print('  CPU 失败:', str(e)[:60])

        # GPU
        if torch.cuda.is_available():
            try:
                gpu_ms = measure(net, torch.device('cuda'), a.imgsz, a.iters)
                rec['gpu_ms'] = round(gpu_ms, 2)
                rec['gpu_fps'] = round(1000 / gpu_ms, 1)
                print('  GPU : %.2f ms → %.1f FPS' % (gpu_ms, 1000 / gpu_ms))
            except Exception as e:
                rec['gpu_ms'] = ''
                print('  GPU 失败:', str(e)[:60])
        else:
            rec['gpu_ms'] = ''
            print('  GPU : 不可用')

        # ONNX
        if not a.skip_onnx:
            try:
                onnx_path = os.path.splitext(p)[0] + '.onnx'
                if not os.path.isfile(onnx_path):
                    m.export(format='onnx', imgsz=a.imgsz, opset=12, dynamic=False)
                import onnxruntime as ort
                sess = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
                iname = sess.get_inputs()[0].name
                x = np.zeros((1, 3, a.imgsz, a.imgsz), dtype=np.float32)
                for _ in range(10):
                    sess.run(None, {iname: x})
                ts = []
                for _ in range(a.iters):
                    t0 = time.perf_counter()
                    sess.run(None, {iname: x})
                    ts.append((time.perf_counter() - t0) * 1000)
                onnx_ms = st.median(ts)
                rec['onnx_ms'] = round(onnx_ms, 2)
                rec['onnx_fps'] = round(1000 / onnx_ms, 1)
                print('  ONNX: %.2f ms → %.1f FPS' % (onnx_ms, 1000 / onnx_ms))
            except Exception as e:
                rec['onnx_ms'] = ''
                print('  ONNX 跳过:', str(e)[:70])
        else:
            rec['onnx_ms'] = ''

        rows.append(rec)

    keys = ['weights', 'imgsz', 'gpu_ms', 'gpu_fps', 'cpu_ms', 'cpu_fps', 'onnx_ms', 'onnx_fps']
    with io.open(a.out, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in keys})
    print('\n已写出:', a.out)


if __name__ == '__main__':
    main()

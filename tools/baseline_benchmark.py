# -*- coding: utf-8 -*-
"""统一协议的基线对比: 同一数据集 / 同一 val / 同一 imgsz, 输出论文表

论文表所需列: mAP50, mAP50-95, P, R, Params(M), FLOPs(G), 前向延迟(ms), 来源

两种用法:
  # 1) 只评测已有权重(快速出表, 无需训练)
  python tools/baseline_benchmark.py --eval-only --weights best.pt --name "YOLO11+CBAM (ours)"

  # 2) 训练+评测一组基线(GPU, 各模型权重会存到 runs/bench/)
  python tools/baseline_benchmark.py --train --device 0 --epochs 100 \\
      --models yolo11n yolov8n rtdetr-l

结果追加写入 experiments/baseline_compare.csv
"""
import argparse
import csv
import os
import sys
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
import Config  # noqa: E402

REPORT = os.path.join(BASE, 'experiments', 'baseline_compare.csv')
DATA = os.path.join(BASE, 'drone_bird.yaml')
FIELDS = ['model', 'imgsz', 'epochs', 'seed', 'mAP50', 'mAP50_95', 'precision',
          'recall', 'params_M', 'flops_G', 'latency_ms', 'weights', 'note']


def _latency(model, imgsz, n=20):
    """单帧前向延迟(含预处理, 不含 NMS 后的绘制)"""
    import numpy as np
    img = (np.random.rand(imgsz, imgsz, 3) * 255).astype('uint8')
    model.predict(img, imgsz=imgsz, verbose=False, conf=0.25)   # 预热
    ts = []
    for _ in range(n):
        t0 = time.time()
        model.predict(img, imgsz=imgsz, verbose=False, conf=0.25)
        ts.append((time.time() - t0) * 1000)
    ts.sort()
    return sum(ts) / len(ts)


def evaluate(weights, name, imgsz, seed, epochs, note=''):
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import get_flops
    m = YOLO(weights, task='detect')
    print('[eval] %s <- %s' % (name, weights))
    r = m.val(data=DATA, imgsz=imgsz, seed=seed, verbose=False, plots=False)
    try:
        params = sum(p.numel() for p in m.model.parameters()) / 1e6
    except Exception:
        params = float('nan')
    try:
        flops = get_flops(m.model, imgsz)
    except Exception:
        flops = float('nan')
    lat = _latency(m, imgsz)
    row = {
        'model': name, 'imgsz': imgsz, 'epochs': epochs, 'seed': seed,
        'mAP50': round(float(r.box.map50), 4),
        'mAP50_95': round(float(r.box.map), 4),
        'precision': round(float(r.box.mp), 4),
        'recall': round(float(r.box.mr), 4),
        'params_M': round(params, 2) if params == params else '',
        'flops_G': round(flops, 1) if flops == flops else '',
        'latency_ms': round(lat, 1),
        'weights': os.path.basename(weights),
        'note': note,
    }
    print('   mAP50=%.4f  mAP50-95=%.4f  P=%.4f  R=%.4f  %.1fms'
          % (row['mAP50'], row['mAP50_95'], row['precision'], row['recall'], row['latency_ms']))
    return row


def train_and_eval(arch, imgsz, epochs, seed, device, batch):
    from ultralytics import YOLO
    print('[train] %s  epochs=%d seed=%d device=%s' % (arch, epochs, seed, device))
    m = YOLO('%s.pt' % arch)
    m.train(data=DATA, epochs=epochs, imgsz=imgsz, seed=seed, device=device,
            batch=batch, project=os.path.join(BASE, 'runs', 'bench'), name=arch,
            exist_ok=True, plots=False, verbose=False)
    w = os.path.join(BASE, 'runs', 'bench', arch, 'weights', 'best.pt')
    return evaluate(w, arch, imgsz, seed, epochs, note='trained')


def append(rows):
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    new = not os.path.exists(REPORT)
    with open(REPORT, 'a', encoding='utf-8-sig' if new else 'utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for r in rows:
            w.writerow(r)
    print('[write]', REPORT)


def main():
    ap = argparse.ArgumentParser(description='基线对比评测(统一协议)')
    ap.add_argument('--eval-only', action='store_true', help='只评测, 不训练')
    ap.add_argument('--weights', default=Config.model_path, help='--eval-only 时的权重')
    ap.add_argument('--name', default='YOLO11+CBAM', help='表格中显示的模型名')
    ap.add_argument('--train', action='store_true', help='训练一组基线')
    ap.add_argument('--models', nargs='+',
                    default=['yolo11n', 'yolov8n', 'yolov10n', 'rtdetr-l'],
                    help='要训练的架构(不含 .pt)')
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--imgsz', type=int, default=int(getattr(Config, 'infer_imgsz', 640)))
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--batch', type=int, default=8)
    a = ap.parse_args()

    rows = []
    if a.eval_only:
        rows.append(evaluate(a.weights, a.name, a.imgsz, a.seed, 0, note='deployed'))
    if a.train:
        for arch in a.models:
            try:
                rows.append(train_and_eval(arch, a.imgsz, a.epochs, a.seed,
                                           a.device, a.batch))
            except Exception as e:
                print('[skip] %s 失败: %s' % (arch, str(e)[:150]))
    if not rows:
        ap.print_help()
        return 1
    append(rows)
    return 0


if __name__ == '__main__':
    sys.exit(main())

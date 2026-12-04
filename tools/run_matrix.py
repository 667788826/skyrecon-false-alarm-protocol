# -*- coding: utf-8 -*-
"""实验矩阵执行器（超算/多卡通用，可断点续跑）

矩阵 = 数据集 × 模型 × 种子。每完成一个组合就追加一行 CSV，中断后重跑自动跳过已完成项。

用法:
  python tools/run_matrix.py --list                       # 查看预定义矩阵
  python tools/run_matrix.py --run --device 0 --imgsz 640 --epochs 100
  python tools/run_matrix.py --run --only clean           # 只跑 clean 数据集
  python tools/run_matrix.py --run --seeds 0 1 2          # 三种子
  python tools/run_matrix.py --stats                      # 汇总 mean±std

产物:
  runs/matrix/<tag>/weights/best.pt
  experiments/matrix_results.csv
"""
import argparse
import csv
import json
import os
import sys
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

OUT = os.path.join(BASE, 'runs', 'matrix')
CSV = os.path.join(BASE, 'experiments', 'matrix_results.csv')
FIELDS = ['dataset', 'model', 'seed', 'imgsz', 'epochs', 'mAP50', 'mAP50_95',
          'precision', 'recall', 'params_M', 'weights', 'status', 'seconds']

DATASETS = {
    # name: (本地目录, 说明)；超算上用 SKYRECON_DATA_ROOT 覆盖根目录
    'v4':       (r'D:\datasets\skyrecon_v4',         'v4 统一清洗版（5,029 图，含 865 背景）'),
    'v4nobg':   (r'D:\datasets\skyrecon_v4_nobg',    'v4 同划分去背景（4,164 图）——硬负样本消融对照'),
    'visdrone': (r'datasets\visdrone',                '公开基准 VisDrone-DET（10 类）'),
    'clean':    (r'D:\datasets\drone_bird_clean',     '旧：v2 清洗版（留档）'),
    'upgraded': (r'D:\datasets\drone_bird_upgraded',  '旧：v2+背景（留档）'),
}

MODELS = {
    # 基线
    'yolo11n':  {'cfg': 'yolo11n.yaml',            'note': '基线（从零）'},
    # 升级候选
    'p2':       {'cfg': 'yolo11-P2.yaml',          'note': 'P2 小目标检测头（本文升级）'},
    'cbam':     {'cfg': 'yolo11-CBAM.yaml',         'note': 'CBAM（已证无增益，留档对照）'},
    # 同档 SOTA 对照（n 规模，2 - 3 M 参数）
    'yolov8n':  {'cfg': 'yolov8n.yaml',            'note': 'SOTA 对照 (2023)'},
    'yolov9t':  {'cfg': 'yolov9t.yaml',            'note': 'SOTA 对照 (2024, 2.13M)'},
    'yolov10n': {'cfg': 'yolov10n.yaml',           'note': 'SOTA 对照 (2024, 免NMS)'},
    'yolov12n': {'cfg': 'yolo12n.yaml',            'note': 'SOTA 对照 (2025, 区域注意力)'},
    # 跨档参考（参数量 12 倍，不参与同档比较）
    'rtdetr-l': {'cfg': 'rtdetr-l.yaml',           'note': '端到端参考（32.97M，仅参考）'},
}

# 预定义矩阵（按论文需要排序，前面的最重要）
MATRIX = [
    # 阶段 A：v4 主结果（Table 2 重跑，3 种子）
    ('v4',     'yolo11n', [0, 1, 2]),
    ('v4',     'cbam',    [0, 1, 2]),
    # 阶段 B：硬负样本单变量消融（同划分，只差 865 张背景）
    ('v4nobg', 'yolo11n', [0, 1, 2]),
    ('v4nobg', 'cbam',    [0, 1, 2]),
    # 阶段 C：公开基准 vs SOTA
    ('visdrone', 'yolov8n',    [0]),
    ('visdrone', 'yolov10n',   [0]),
    ('visdrone', 'yolo11n',    [0]),
    ('visdrone', 'cbam',       [0]),
    ('visdrone', 'rtdetr-l', [0]),
]



DATA_ROOT_ENV = os.environ.get('SKYRECON_DATA_ROOT', '').strip()


def yaml_for(ds):
    """本地用绝对路径；超算上用 $SKYRECON_DATA_ROOT/<目录名>/data.yaml"""
    local_dir, _note = DATASETS[ds]
    if DATA_ROOT_ENV:
        base = os.path.basename(local_dir.rstrip('\\/'))
        return _heal(os.path.join(DATA_ROOT_ENV, base, 'data.yaml'))
    if not os.path.isabs(local_dir):
        return _heal(os.path.join(BASE, local_dir, 'data.yaml'))
    return _heal(os.path.join(local_dir, 'data.yaml'))


def _heal(yaml_path):
    """若 data.yaml 里的 path 指向不存在的目录，重写为本目录（跨机器搬运后自愈）"""
    try:
        import yaml as _y
        with open(yaml_path, encoding='utf-8') as f:
            cfg = _y.safe_load(f) or {}
        declared = str(cfg.get('path', '') or '')
        real_dir = os.path.dirname(yaml_path)
        if declared and os.path.isdir(declared):
            return yaml_path
        if not declared:
            return yaml_path
        print('[heal] %s 的 path 不存在(%s)，重写为 %s' % (
            os.path.basename(yaml_path), declared, real_dir), flush=True)
        cfg['path'] = real_dir.replace('\\', '/')
        with open(yaml_path, 'w', encoding='utf-8', newline='\n') as f:
            _y.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
        return yaml_path
    except Exception as e:
        print('[heal] 跳过(%s): %s' % (yaml_path, str(e)[:60]), flush=True)
        return yaml_path

def tag(ds, model, seed):
    return '%s_%s_s%d' % (ds, model, seed)


def done_set():
    s = set()
    if os.path.exists(CSV):
        with open(CSV, encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                if r.get('status') == 'ok':
                    s.add(tag(r['dataset'], r['model'], int(r['seed'])))
    return s


def append(row):
    os.makedirs(os.path.dirname(CSV), exist_ok=True)
    new = not os.path.exists(CSV)
    with open(CSV, 'a', encoding='utf-8-sig' if new else 'utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, '') for k in FIELDS})


def run_one(ds, model, seed, a):
    from ultralytics import YOLO
    yaml = yaml_for(ds)
    if not os.path.exists(yaml):
        print('  [skip] 数据集配置不存在: %s' % yaml, flush=True)
        append({'dataset': ds, 'model': model, 'seed': seed, 'imgsz': a.imgsz,
                'epochs': a.epochs, 'status': 'no_yaml'})
        return
    cfg = MODELS[model]['cfg']
    name = tag(ds, model, seed)
    print('=' * 70, flush=True)
    print('[run] %s | %s | seed=%d | %s' % (name, cfg, seed, DATASETS[ds][1]), flush=True)
    t0 = time.time()
    if model.startswith('rtdetr'):
        from ultralytics import RTDETR        # RT-DETR 不能用 YOLO() 加载
        m = RTDETR(cfg)
    else:
        m = YOLO(cfg)
    m.train(data=yaml, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
            workers=a.workers, seed=seed, patience=a.patience, project=OUT, name=name,
            exist_ok=True, plots=False, verbose=False, amp=True, cache=a.cache)
    sec = time.time() - t0
    w = os.path.join(OUT, name, 'weights', 'best.pt')
    r = m.val(data=yaml, imgsz=a.imgsz, verbose=False, plots=False)
    try:
        params = sum(p.numel() for p in m.model.parameters()) / 1e6
    except Exception:
        params = ''
    row = {'dataset': ds, 'model': model, 'seed': seed, 'imgsz': a.imgsz,
           'epochs': a.epochs, 'mAP50': round(float(r.box.map50), 4),
           'mAP50_95': round(float(r.box.map), 4),
           'precision': round(float(r.box.mp), 4), 'recall': round(float(r.box.mr), 4),
           'params_M': round(params, 2) if params else '',
           'weights': os.path.relpath(w, BASE), 'status': 'ok', 'seconds': round(sec)}
    append(row)
    print('[done] mAP50=%.4f mAP50-95=%.4f  (%.1f min)' % (
        row['mAP50'], row['mAP50_95'], sec / 60), flush=True)


def stats():
    if not os.path.exists(CSV):
        print('还没有结果')
        return
    import statistics as st
    from collections import defaultdict
    g = defaultdict(lambda: defaultdict(list))
    with open(CSV, encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if r['status'] != 'ok':
                continue
            g[(r['dataset'], r['model'])]['mAP50'].append(float(r['mAP50']))
            g[(r['dataset'], r['model'])]['mAP50_95'].append(float(r['mAP50_95']))
    print('%-12s %-12s %3s %-22s %-22s' % ('dataset', 'model', 'n', 'mAP50 mean±std', 'mAP50-95 mean±std'))
    for (ds, mo), v in sorted(g.items()):
        a1, a2 = v['mAP50'], v['mAP50_95']
        s1 = st.stdev(a1) if len(a1) > 1 else 0
        s2 = st.stdev(a2) if len(a2) > 1 else 0
        print('%-12s %-12s %3d %-22s %-22s' % (
            ds, mo, len(a1),
            '%.4f ± %.4f' % (st.mean(a1), s1),
            '%.4f ± %.4f' % (st.mean(a2), s2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--run', action='store_true')
    ap.add_argument('--stats', action='store_true')
    ap.add_argument('--only', default=None, help='clean / upgraded / visdrone')
    ap.add_argument('--model', default=None)
    ap.add_argument('--seeds', nargs='+', type=int, default=None, help='覆盖矩阵种子')
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--device', default='0')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--patience', type=int, default=20)
    ap.add_argument('--cache', default='ram', help='ram/disk/False')
    a = ap.parse_args()

    if a.list:
        n = 0
        for ds, mo, seeds in MATRIX:
            print('%-12s %-12s seeds=%s   %s' % (ds, mo, seeds, DATASETS[ds][1]))
            n += len(seeds)
        print('\n矩阵内合计 %d 次训练（未计 --only/--model 过滤）' % n)
        print('\n可用模型（--model 可直接指定，不要求在矩阵内）：')
        for k in sorted(MODELS):
            print('  %-10s %-22s %s' % (k, MODELS[k]['cfg'], MODELS[k]['note']))
        print('\n示例： --run --only v4 --model p2 --seeds 0 1 2')
        return
    if a.stats:
        stats()
        return
    if not a.run:
        ap.print_help()
        return

    finished = done_set()
    print('已完成 %d 个组合，开始执行…' % len(finished), flush=True)

    # 若指定了 MATRIX 未收录的模型，直接构造任务（默认数据集 v4，默认 3 个种子）
    tasks = list(MATRIX)
    if a.model and a.model in MODELS:
        datasets_to_run = (a.only,) if a.only else ('v4',)
        for ds in datasets_to_run:
            # 只有当 (数据集, 模型) 这个组合确实不在矩阵里时才补一条
            if not any(d == ds and mo == a.model for d, mo, _ in MATRIX):
                tasks.append((ds, a.model, [0, 1, 2]))

    for ds, mo, seeds in tasks:
        if a.only and ds != a.only:
            continue
        if a.model and mo != a.model:
            continue
        for sd in (a.seeds or seeds):
            if tag(ds, mo, sd) in finished:
                print('[skip] 已完成: %s' % tag(ds, mo, sd), flush=True)
                continue
            try:
                run_one(ds, mo, sd, a)
            except Exception as e:
                print('[FAIL] %s: %s' % (tag(ds, mo, sd), str(e)[:200]), flush=True)
                append({'dataset': ds, 'model': mo, 'seed': sd, 'imgsz': a.imgsz,
                        'epochs': a.epochs, 'status': 'fail:%s' % str(e)[:60]})
    print('\n全部任务结束，汇总：', flush=True)
    stats()


if __name__ == '__main__':
    main()

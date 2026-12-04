# -*- coding: utf-8 -*-
"""校验稿内数字与实验台账是否一致（含数据集统计、参数量、延迟）

用法:
  python tools\\check_manuscript.py ^
      --md docs\\Manuscript_v2_20261205.md ^
      --matrix 数据\\matrix_results.csv --bg 数据\\eval_bg.csv ^
      --val 数据\\eval_val_fixed.csv --lat 数据\\latency.csv ^
      --manifest D:\\datasets\\skyrecon_v4\\manifest.csv
"""
import argparse
import csv
import io
import os
import statistics as st


def load_csv(p):
    if not p or not os.path.isfile(p):
        return []
    for enc in ('utf-8-sig', 'gbk'):
        try:
            return list(csv.DictReader(io.open(p, encoding=enc)))
        except Exception:
            continue
    return []


def mean_sd(vals):
    return '%.4f ± %.4f' % (st.mean(vals), st.stdev(vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--md', required=True)
    ap.add_argument('--matrix', default='')
    ap.add_argument('--bg', default='')
    ap.add_argument('--val', default='')
    ap.add_argument('--lat', default='')
    ap.add_argument('--manifest', default='')
    a = ap.parse_args()

    md = io.open(a.md, encoding='utf-8').read()
    checks = []

    # ---------- 1) 主表 / SOTA 表 ----------
    rows = load_csv(a.matrix)
    g = {}
    for r in rows:
        if r.get('status') and r['status'] != 'ok':
            continue
        if r.get('dataset') != 'v4':
            continue
        g.setdefault(r['model'], []).append(r)

    for mo in ('yolo11n', 'cbam', 'yolov8n', 'yolov9t', 'yolov10n', 'yolov12n'):
        if mo in g and len(g[mo]) > 1:
            vals = [float(x['mAP50']) for x in g[mo]]
            checks.append(('%s mAP50' % mo, mean_sd(vals), True))
            checks.append(('%s params' % mo, '%.2f' % float(g[mo][0]['params_M']), True))

    gn = {}
    for r in rows:
        if r.get('dataset') == 'v4nobg':
            gn.setdefault(r['model'], []).append(float(r['mAP50']))
    if 'yolo11n' in gn and len(gn['yolo11n']) > 1:
        checks.append(('v4_nobg mAP50', mean_sd(gn['yolo11n']), True))

    # ---------- 2) FPFR ----------
    for r in load_csv(a.bg):
        if r['run'].startswith('v4_yolo11n'):
            checks.append(('v4 FPFR', '%.2f%%' % (float(r['FPFR']) * 100), True))
            checks.append(('v4 FP/frame', '%.3f' % float(r['FP_per_frame']), True))
        if r['run'].startswith('v4nobg'):
            checks.append(('v4nobg FPFR', '%.2f%%' % (float(r['FPFR']) * 100), True))
            checks.append(('v4nobg FP/frame', '%.3f' % float(r['FP_per_frame']), True))

    # ---------- 3) 分类型 / 分尺寸 / 每类 AP ----------
    for r in load_csv(a.val):
        tag = 'base' if r['run'].startswith('v4_yolo11n') else 'cbam'
        for k in ('R_small', 'R_medium', 'R_large'):
            checks.append(('%s %s' % (tag, k), '%.3f' % float(r[k]), True))
        if r.get('AP50_bird'):
            checks.append(('%s AP50 bird' % tag, '%.3f' % float(r['AP50_bird']), tag == 'base'))
            checks.append(('%s AP50 drone' % tag, '%.3f' % float(r['AP50_drone']), tag == 'base'))

    # ---------- 4) 延迟 ----------
    lat = load_csv(a.lat)
    if lat:
        by = {}
        for r in lat:
            by.setdefault(r['weights'].split('_s')[0], []).append(r)
        for run, rs in by.items():
            if rs and rs[0].get('gpu_fps'):
                checks.append(('%s GPU FPS' % run, '%.1f' % st.mean(float(x['gpu_fps']) for x in rs), False))
            if rs and rs[0].get('onnx_ms'):
                checks.append(('%s ONNX ms' % run, '%.1f' % st.mean(float(x['onnx_ms']) for x in rs), False))

    # ---------- 5) 数据集统计 ----------
    man = load_csv(a.manifest)
    if man:
        tot = len(man)
        b = sum(int(r['bird'] or 0) for r in man)
        d = sum(int(r['drone'] or 0) for r in man)
        empty = sum(1 for r in man if int(r['bird'] or 0) == 0 and int(r['drone'] or 0) == 0)
        sp = {}
        for s in ('train', 'val', 'test'):
            sp[s] = sum(1 for r in man if r['split'] == s)
        checks += [
            ('dataset total', '{:,}'.format(tot), True),
            ('train images', '{:,}'.format(sp['train']), True),
            ('val images', '{:,}'.format(sp['val']), True),
            ('test images', '{:,}'.format(sp['test']), True),
            ('bird boxes', '{:,}'.format(b), True),
            ('drone boxes', '{:,}'.format(d), True),
            ('background frames', '{:,}'.format(empty), True),
            ('total boxes', '{:,}'.format(b + d), True),
        ]

    # ---------- 6) 禁用项 ----------
    banned = [
        ('old baseline 0.8299', '0.8299'),
        ('old CBAM 0.8200', '0.8200'),
        ('old dataset size 1,805', '1,805'),
        ('old val size 341-image', '341-image'),
        ('old recall gain +4.8', '+4.8'),
        ('old precision loss 5.3', '5.3 points'),
        ('leftover (verified)', '(verified)'),
        ('double period Guan, J..', 'Guan, J..'),
        ('TODO marker', 'TODO'),
    ]

    # ---------- 执行 ----------
    ok = fail = 0
    print('=' * 78)
    print('稿内数字校验 —', os.path.basename(a.md))
    print('=' * 78)
    for desc, expect, required in checks:
        hit = expect in md
        mark = 'OK' if hit else ('MISSING' if required else 'absent(opt)')
        print('  %-26s %-20s %s' % (desc, expect, mark))
        if hit:
            ok += 1
        elif required:
            fail += 1

    print()
    print('=' * 78)
    print('禁用项（旧数字 / 格式硬伤）')
    print('=' * 78)
    bad = 0
    for desc, needle in banned:
        hit = needle in md
        print('  %-26s %-20s %s' % (desc, needle, 'FOUND (BAD)' if hit else 'clean'))
        if hit:
            bad += 1

    print()
    print('=' * 78)
    print('结果: 数值检查 %d 通过 / %d 缺失（必填）| 禁用项 %d 命中' % (ok, fail, bad))
    print('=' * 78)
    return 0 if (fail == 0 and bad == 0) else 1


if __name__ == '__main__':
    raise SystemExit(main())

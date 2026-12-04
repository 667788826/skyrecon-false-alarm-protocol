# -*- coding: utf-8 -*-
"""从 matrix_results.csv 生成 Table 3（同协议对比，mean±std）

用法:
  python tools/make_compare_table.py --csv experiments/matrix_results.csv --out Table3

输出:
  Table3.md   —— 可直接贴进论文
  Table3.csv  —— 便于 Excel 排版
"""
import argparse
import csv
import io
import os
import statistics as st

ORDER = ['yolov8n', 'yolov9t', 'yolov10n', 'yolo11n', 'cbam', 'yolo12n', 'p2', 'rtdetr-l']
LABEL = {
    'yolov8n': 'YOLOv8n', 'yolov9t': 'YOLOv9t', 'yolov10n': 'YOLOv10n',
    'yolo11n': 'YOLO11n (baseline)', 'cbam': 'YOLO11n + CBAM',
    'yolo12n': 'YOLOv12n', 'p2': 'Ours (P2 head)', 'rtdetr-l': 'RT-DETR-l (reference)',
}
NOTE = {
    'yolo11n': '*', 'cbam': '', 'yolov8n': '', 'yolov9t': '', 'yolov10n': '',
    'yolo12n': '', 'p2': '**', 'rtdetr-l': '',
}
COLS = ['mAP50', 'mAP50_95', 'precision', 'recall']


def ms(vals):
    if not vals:
        return '—'
    if len(vals) == 1:
        return '%.4f' % vals[0]
    return '%.4f ± %.4f' % (st.mean(vals), st.stdev(vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', required=True)
    ap.add_argument('--out', default='Table3')
    ap.add_argument('--dataset', default='v4', help='只统计该数据集（默认 v4）')
    a = ap.parse_args()

    rows = list(csv.DictReader(io.open(a.csv, encoding='utf-8-sig')))
    if a.dataset:
        rows = [r for r in rows if r.get('dataset') == a.dataset]
    if not rows:
        print('没有匹配的数据行')
        return

    groups = {}
    for r in rows:
        if r.get('status') and r['status'] != 'ok':
            continue
        groups.setdefault(r['model'], []).append(r)

    models = [m for m in ORDER if m in groups] + \
             [m for m in groups if m not in ORDER]

    md = []
    md.append('| Model | Params (M) | mAP50 | mAP50−95 | Precision | Recall | seeds |')
    md.append('|---|---|---|---|---|---|---|')
    out_rows = []
    for m in models:
        g = groups[m]
        vals = {k: [float(x[k]) for x in g if x.get(k)] for k in COLS}
        params = float(g[0]['params_M']) if g[0].get('params_M') else float('nan')
        label = LABEL.get(m, m)
        md.append('| %s | %.2f | %s | %s | %s | %s | %d |' % (
            label, params,
            ms(vals['mAP50']), ms(vals['mAP50_95']),
            ms(vals['precision']), ms(vals['recall']), len(g)))
        out_rows.append({
            'model': m, 'label': label, 'params_M': params, 'n_seeds': len(g),
            'mAP50': ms(vals['mAP50']), 'mAP50_95': ms(vals['mAP50_95']),
            'precision': ms(vals['precision']), 'recall': ms(vals['recall']),
        })

    md_path = a.out + '.md'
    csv_path = a.out + '.csv'
    io.open(md_path, 'w', encoding='utf-8', newline='\n').write('\n'.join(md) + '\n')
    with io.open(csv_path, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)

    print('\n'.join(md))
    print()
    print('已写出:', md_path, '与', csv_path)


if __name__ == '__main__':
    main()

# -*- coding: utf-8 -*-
"""分类型 / 分尺寸评估 + 背景误报帧率（FPFR）

在 4060 机器上运行（需 ultralytics 8.3.90 环境，与权重同版本）

用法:
  # 1) 全部 12 个权重，跑 val 得到分类型 AP + 分尺寸召回
  python tools/eval_per_class_size.py --weights runs/matrix/*/weights/best.pt \
      --data D:/datasets/skyrecon_v4/data.yaml --split val --out eval_val.csv

  # 2) 背景误报（需要一文件夹纯背景帧）
  python tools/eval_per_class_size.py --weights runs/matrix/*/weights/best.pt \
      --bg-dir D:/datasets/bg_eval --out eval_bg.csv

  # 3) 只跑某一组
  python tools/eval_per_class_size.py --weights runs/matrix/v4_*/weights/best.pt ...

输出 CSV 列:
  weights, n_img, mAP50, mAP50-95, AP50_bird, AP50_drone,
  R_small, R_medium, R_large, R_bird, R_drone, FPFR(仅背景模式)
"""
import argparse
import csv
import glob
import io
import os

import cv2
import numpy as np
import yaml

API = None  # 延迟导入，避免无 GPU 环境报错


def load_model(w):
    global API
    if API is None:
        from ultralytics import YOLO
        API = YOLO
    return API(w)


def read_gt(lbl_path):
    """返回 [(cls, x1, y1, x2, y2)] 的归一化框（转成 xyxy 归一化）"""
    out = []
    if not os.path.isfile(lbl_path):
        return out
    with io.open(lbl_path, 'r', errors='replace') as f:
        for line in f:
            p = line.split()
            if len(p) != 5:
                continue
            c = int(float(p[0]))
            cx, cy, w, h = [float(v) for v in p[1:]]
            out.append((c, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
    return out


def iou(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def size_bucket(w_norm, h_norm, img_w=640, img_h=640):
    """按像素面积分桶（用 640 输入折算，和 COCO 口径一致）"""
    area = (w_norm * img_w) * (h_norm * img_h)
    if area < 32 ** 2:
        return 'small'
    if area < 96 ** 2:
        return 'medium'
    return 'large'


def eval_split(model, data_yaml, split, args):
    """val 一次拿分类型 mAP；再用 predict 做分尺寸召回"""
    r = model.val(data=data_yaml, split=split, imgsz=args.imgsz,
                  conf=args.conf, iou=args.iou, verbose=False, plots=False)
    b = r.box
    per_class = {}
    if hasattr(b, 'ap_class_index') and hasattr(b, 'maps'):
        for i, ci in enumerate(b.ap_class_index):
            per_class[int(ci)] = float(b.maps[i])

    # 手动按尺寸统计召回
    root = os.path.dirname(os.path.abspath(data_yaml))
    with io.open(data_yaml, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    img_dir = os.path.join(root, cfg.get(split, 'images/%s' % split))
    lbl_dir = img_dir.replace('images', 'labels')
    if not os.path.isdir(lbl_dir):
        lbl_dir = os.path.join(root, 'labels', split)

    cnt = {'small': [0, 0], 'medium': [0, 0], 'large': [0, 0]}
    cls_cnt = {0: [0, 0], 1: [0, 0]}
    files = sorted(os.listdir(img_dir)) if os.path.isdir(img_dir) else []
    for fn in files:
        ip = os.path.join(img_dir, fn)
        gt = read_gt(os.path.join(lbl_dir, os.path.splitext(fn)[0] + '.txt'))
        if not gt:
            continue
        res = model.predict(ip, imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                            verbose=False, device=args.device)
        preds = []
        if res and res[0].boxes is not None and len(res[0].boxes) > 0:
            xy = res[0].boxes.xyxyn.cpu().numpy()
            cl = res[0].boxes.cls.cpu().numpy().astype(int)
            preds = [(int(cl[i]), float(xy[i][0]), float(xy[i][1]),
                      float(xy[i][2]), float(xy[i][3])) for i in range(len(cl))]
        for (gc, gx1, gy1, gx2, gy2) in gt:
            bk = size_bucket(gx2 - gx1, gy2 - gy1)
            cnt[bk][0] += 1
            cls_cnt.setdefault(gc, [0, 0])[gc and 1 or 0] += 0  # 占位
            hit = any(iou((gx1, gy1, gx2, gy2),
                          (px1, py1, px2, py2)) >= args.iou and pc == gc
                       for (pc, px1, py1, px2, py2) in preds)
            if hit:
                cnt[bk][1] += 1
                cls_cnt[gc][1] += 1
            cls_cnt[gc][0] += 1

    def rate_(pair):
        return (pair[1] / pair[0]) if pair[0] > 0 else float('nan')

    return {
        'n_img': len(files),
        'mAP50': round(float(b.map50), 4),
        'mAP50-95': round(float(b.map), 4),
        'AP50_bird': round(per_class.get(0, float('nan')), 4),
        'AP50_drone': round(per_class.get(1, float('nan')), 4),
        'R_small': round(rate_(cnt['small']), 4),
        'R_medium': round(rate_(cnt['medium']), 4),
        'R_large': round(rate_(cnt['large']), 4),
        'R_bird': round(rate_(cls_cnt.get(0, [0, 0])), 4),
        'R_drone': round(rate_(cls_cnt.get(1, [0, 0])), 4),
        'n_small': cnt['small'][0],
        'FPFR': '',
    }


def eval_background(model, bg_dir, args):
    """纯背景帧上的误报帧率"""
    files = [f for f in sorted(os.listdir(bg_dir))
             if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp'))]
    fp_frames = 0
    total_pred = 0
    for fn in files:
        res = model.predict(os.path.join(bg_dir, fn), imgsz=args.imgsz,
                            conf=args.conf, iou=args.iou, verbose=False,
                            device=args.device)
        if res and res[0].boxes is not None and len(res[0].boxes) > 0:
            fp_frames += 1
            total_pred += len(res[0].boxes)
    return {
        'n_img': len(files),
        'FPFR': round(fp_frames / len(files), 4) if files else float('nan'),
        'FP_per_frame': round(total_pred / len(files), 3) if files else float('nan'),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', nargs='+', required=True, help='权重路径或通配符')
    ap.add_argument('--data', default='D:/datasets/skyrecon_v4/data.yaml')
    ap.add_argument('--split', default='val', choices=['val', 'test', 'train'])
    ap.add_argument('--bg-dir', default='', help='纯背景帧目录（给了就跑 FPFR 模式）')
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--conf', type=float, default=0.25)
    ap.add_argument('--iou', type=float, default=0.5)
    ap.add_argument('--device', default='0')
    ap.add_argument('--out', default='eval_out.csv')
    a = ap.parse_args()

    paths = []
    for w in a.weights:
        paths.extend(sorted(glob.glob(w)) if any(ch in w for ch in '*?') else [w])
    if not paths:
        print('没有匹配到权重'); return

    rows = []
    for w in paths:
        name = os.path.basename(os.path.dirname(os.path.dirname(w)))
        print('[eval] %s' % name, flush=True)
        m = load_model(w)
        if a.bg_dir:
            d = eval_background(m, a.bg_dir, a)
            d['weights'] = name
            print('   FPFR=%s  FP/帧=%s  (%d 帧)' % (d['FPFR'], d['FP_per_frame'], d['n_img']))
        else:
            d = eval_split(m, a.data, a.split, a)
            d['weights'] = name
            print('   mAP50=%.4f mAP95=%.4f | AP50 bird=%.4f drone=%.4f | R(s/m/l)=%s/%s/%s'
                  % (d['mAP50'], d['mAP50-95'], d['AP50_bird'], d['AP50_drone'],
                     d['R_small'], d['R_medium'], d['R_large']))
        rows.append(d)

    keys = ['weights', 'n_img', 'mAP50', 'mAP50-95', 'AP50_bird', 'AP50_drone',
            'R_small', 'R_medium', 'R_large', 'R_bird', 'R_drone', 'n_small',
            'FPFR', 'FP_per_frame']
    with io.open(a.out, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in keys})
    print('\n已写出:', a.out)


if __name__ == '__main__':
    main()

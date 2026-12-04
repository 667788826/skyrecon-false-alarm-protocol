# -*- coding: utf-8 -*-
"""一键评测：自动挑背景帧 -> FPFR -> 分类型/分尺寸 -> 跨域（全在 GPU 上跑）

放在 work\\skyrecon 目录下运行（与 runs\\matrix、..\\data 同级）

示例:
  python tools\\auto_eval_all.py --device 0 --n-bg 300 ^
      --bg-source "D:\\datasets\\_new" ^
      --matis-dir "D:\\datasets\\matis799"

产物:
  eval_bg.csv        背景帧误报（v4 vs v4nobg）
  eval_val.csv       分类型 / 分尺寸（val）
  eval_matis.csv     跨域（可选）
  bg_eval\\           自动挑出的背景帧（可人工抽查后复用）
  bg_montage\\        拼图，供人工速览确认
"""
import argparse
import glob
import io
import os
import random
import shutil
import sys

# 优先使用本代码包内的 ultralytics（避免被 site-packages 旧版覆盖）
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.isdir(os.path.join(_ROOT, 'ultralytics')):
    sys.path.insert(0, _ROOT)

import numpy as np
import yaml


def log(*a):
    print(*a, flush=True)


def pick_background(model, src, out_dir, n_wanted, conf, seed, max_scan):
    """从 src 里挑出模型在高阈值下无检出的图，作为背景帧候选"""
    random.seed(seed)
    files = []
    for ext in ('*.jpg', '*.jpeg', '*.png', '*.bmp', '*.webp'):
        files.extend(glob.glob(os.path.join(src, '**', ext), recursive=True))
    if not files:
        log('[bg] 源目录没有图片:', src)
        return []
    random.shuffle(files)
    files = files[:max_scan]
    log('[bg] 候选源 %d 张，开始筛选（最多扫 %d 张）…' % (len(files), max_scan))

    os.makedirs(out_dir, exist_ok=True)
    picked = []
    for i, f in enumerate(files):
        if len(picked) >= n_wanted:
            break
        try:
            r = model.predict(f, imgsz=640, conf=conf, verbose=False, device=model.device)
        except Exception:
            continue
        boxes = 0 if (not r or r[0].boxes is None) else len(r[0].boxes)
        if boxes == 0:
            dst = os.path.join(out_dir, 'bg_%04d_%s' % (len(picked), os.path.basename(f)))
            try:
                shutil.copy2(f, dst)
                picked.append(dst)
            except Exception:
                continue
        if (i + 1) % 200 == 0:
            log('    已扫 %d 张，已选 %d 张' % (i + 1, len(picked)))
    log('[bg] 选出 %d 张背景帧 -> %s' % (len(picked), out_dir))
    return picked


def make_montages(bg_dir, out_dir, tile=320, cols=5, rows=3):
    """生成拼图，供人工快速确认"""
    import cv2
    os.makedirs(out_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(bg_dir, '*.jpg')) + glob.glob(os.path.join(bg_dir, '*.png')))
    per = tile and cols * rows
    for k in range(0, len(files), per):
        chunk = files[k:k + per]
        canvas = np.zeros((rows * tile, cols * tile, 3), np.uint8)
        for i, f in enumerate(chunk):
            img = cv2.imread(f)
            if img is None:
                continue
            h, w = img.shape[:2]
            s = tile / max(h, w)
            img = cv2.resize(img, (int(w * s), int(h * s)))
            y0 = (tile - img.shape[0]) // 2 + (i // cols) * tile
            x0 = (tile - img.shape[1]) // 2 + (i % cols) * tile
            canvas[y0:y0 + img.shape[0], x0:x0 + img.shape[1]] = img
            cv2.putText(canvas, os.path.basename(f)[:12], (x0 + 4, y0 + 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1, cv2.LINE_AA)
        out = os.path.join(out_dir, 'sheet_%02d.jpg' % (k // per + 1))
        cv2.imwrite(out, canvas)
    log('[montage] 拼图已生成: %s（共 %d 张，供人工速览）' % (out_dir, (len(files) + per - 1) // per))


def eval_bg(model, bg_dir, conf, iou, device):
    files = sorted(os.listdir(bg_dir))
    files = [f for f in files if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp'))]
    fp_frames = 0
    boxes_total = 0
    for f in files:
        r = model.predict(os.path.join(bg_dir, f), imgsz=640, conf=conf, iou=iou,
                          verbose=False, device=device)
        n = 0 if (not r or r[0].boxes is None) else len(r[0].boxes)
        if n > 0:
            fp_frames += 1
            boxes_total += n
    return {
        'n_frames': len(files),
        'FPFR': round(fp_frames / len(files), 4) if files else float('nan'),
        'FP_per_frame': round(boxes_total / len(files), 3) if files else float('nan'),
    }


def iou_xyxy(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def eval_split(model, data_yaml, split, conf, iou, device, imgsz=640):
    # mAP 必须用 ultralytics 默认阈值（conf=0.001, iou=0.7），否则与训练台账不可比
    r = model.val(data=data_yaml, split=split, imgsz=imgsz,
                  verbose=False, plots=False, device=device)
    b = r.box
    # 注意：ultralytics 里 b.maps 是逐类 AP50-95，b.ap50 是逐类 AP50（两个不同属性）
    per50, per95 = {}, {}
    if hasattr(b, 'ap_class_index'):
        idx = list(b.ap_class_index)
        if hasattr(b, 'ap50'):
            for i, ci in enumerate(idx):
                per50[int(ci)] = float(b.ap50[i])
        if hasattr(b, 'maps'):
            for i, ci in enumerate(idx):
                per95[int(ci)] = float(b.maps[i])

    root = os.path.dirname(os.path.abspath(data_yaml))
    cfg = yaml.safe_load(io.open(data_yaml, encoding='utf-8'))
    img_dir = os.path.join(root, cfg.get(split, 'images/%s' % split))
    lbl_dir = img_dir.replace('images', 'labels')
    cnt = {'small': [0, 0], 'medium': [0, 0], 'large': [0, 0]}
    cls = {0: [0, 0], 1: [0, 0]}
    files = sorted(os.listdir(img_dir))
    for fn in files:
        gt = []
        lp = os.path.join(lbl_dir, os.path.splitext(fn)[0] + '.txt')
        if os.path.isfile(lp):
            for line in io.open(lp, errors='replace'):
                p = line.split()
                if len(p) != 5:
                    continue
                c = int(float(p[0]))
                cx, cy, w, h = [float(v) for v in p[1:]]
                gt.append((c, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
        if not gt:
            continue
        rr = model.predict(os.path.join(img_dir, fn), imgsz=imgsz, conf=conf, iou=iou,
                           verbose=False, device=device)
        preds = []
        if rr and rr[0].boxes is not None and len(rr[0].boxes) > 0:
            xy = rr[0].boxes.xyxyn.cpu().numpy()
            cl = rr[0].boxes.cls.cpu().numpy().astype(int)
            preds = [(int(cl[i]), float(xy[i][0]), float(xy[i][1]),
                      float(xy[i][2]), float(xy[i][3])) for i in range(len(cl))]
        for (gc, x1, y1, x2, y2) in gt:
            area = (x2 - x1) * (y2 - y1) * imgsz * imgsz
            bucket = 'small' if area < 32 ** 2 else ('medium' if area < 96 ** 2 else 'large')
            cnt[bucket][0] += 1
            cls.setdefault(gc, [0, 0])[0] += 1
            hit = any(iou_xyxy((x1, y1, x2, y2), (px1, py1, px2, py2)) >= iou and pc == gc
                      for (pc, px1, py1, px2, py2) in preds)
            if hit:
                cnt[bucket][1] += 1
                cls[gc][1] += 1

    rate = lambda p: round(p[1] / p[0], 4) if p[0] else float('nan')
    return {
        'mAP50': round(float(b.map50), 4),
        'mAP50-95': round(float(b.map), 4),
        'AP50_bird': round(per50.get(0, float('nan')), 4),
        'AP50_drone': round(per50.get(1, float('nan')), 4),
        'AP50_95_bird': round(per95.get(0, float('nan')), 4),
        'AP50_95_drone': round(per95.get(1, float('nan')), 4),
        'R_small': rate(cnt['small']), 'R_medium': rate(cnt['medium']),
        'R_large': rate(cnt['large']),
        'R_bird': rate(cls.get(0, [0, 0])), 'R_drone': rate(cls.get(1, [0, 0])),
        'n_small': cnt['small'][0], 'n_medium': cnt['medium'][0], 'n_large': cnt['large'][0],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights-dir', default='runs/matrix')
    ap.add_argument('--pairs', default='v4_yolo11n_s0,v4nobg_yolo11n_s0',
                    help='逗号分隔的 run 名（用于 FPFR 对比）')
    ap.add_argument('--val-pairs', default='v4_yolo11n_s0,v4_cbam_s0')
    ap.add_argument('--data', default='../data/skyrecon_v4/data.yaml')
    ap.add_argument('--bg-source', default='')
    ap.add_argument('--bg-dir', default='bg_eval')
    ap.add_argument('--n-bg', type=int, default=300)
    ap.add_argument('--scan-max', type=int, default=3000)
    ap.add_argument('--conf', type=float, default=0.25)
    ap.add_argument('--conf-pick', type=float, default=0.5)
    ap.add_argument('--iou', type=float, default=0.5)
    ap.add_argument('--device', default='0')
    ap.add_argument('--matis-dir', default='')
    a = ap.parse_args()

    from ultralytics import YOLO

    def load(run):
        p = os.path.join(a.weights_dir, run, 'weights', 'best.pt')
        if not os.path.isfile(p):
            p = os.path.join(a.weights_dir, run, 'best.pt')
        if not os.path.isfile(p):
            raise FileNotFoundError(p)
        return YOLO(p)

    # ---------- 1) 自动挑背景帧 ----------
    if a.bg_source:
        m0 = load(a.pairs.split(',')[0])
        pick_background(m0, a.bg_source, a.bg_dir, a.n_bg, a.conf_pick, 0, a.scan_max)
        try:
            make_montages(a.bg_dir, 'bg_montage')
        except Exception as e:
            log('[montage] 失败（可忽略）:', str(e)[:80])

    # ---------- 2) FPFR ----------
    bg_files = []
    if os.path.isdir(a.bg_dir):
        bg_files = [f for f in os.listdir(a.bg_dir)
                    if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp'))]
    if bg_files:
        rows = []
        for run in a.pairs.split(','):
            run = run.strip()
            if not run:
                continue
            log('[FPFR] %s' % run)
            m = load(run)
            d = eval_bg(m, a.bg_dir, a.conf, a.iou, a.device)
            d['run'] = run
            rows.append(d)
            log('   FPFR=%.2f%%  每帧 %.2f 个框（%d 帧）' % (
                d['FPFR'] * 100, d['FP_per_frame'], d['n_frames']))
        with io.open('eval_bg.csv', 'w', encoding='utf-8-sig', newline='') as f:
            f.write('run,n_frames,FPFR,FP_per_frame\n')
            for r in rows:
                f.write('%s,%d,%.4f,%.3f\n' % (r['run'], r['n_frames'], r['FPFR'], r['FP_per_frame']))
        log('[FPFR] 已写出 eval_bg.csv')
    else:
        log('[FPFR] 跳过（没有背景帧目录）')

    # ---------- 3) 分类型 / 分尺寸 ----------
    vrows = []
    for run in a.val_pairs.split(','):
        run = run.strip()
        if not run:
            continue
        log('[VAL] %s' % run)
        m = load(run)
        d = eval_split(m, a.data, 'val', a.conf, a.iou, a.device)
        d['run'] = run
        vrows.append(d)
        log('   mAP50=%.4f mAP95=%.4f | AP50 bird=%.4f drone=%.4f | R s/m/l = %s/%s/%s' % (
            d['mAP50'], d['mAP50-95'], d['AP50_bird'], d['AP50_drone'],
            d['R_small'], d['R_medium'], d['R_large']))
    if vrows:
        keys = ['run', 'mAP50', 'mAP50-95', 'AP50_bird', 'AP50_drone', 'AP50_95_bird', 'AP50_95_drone',
                'R_small', 'R_medium', 'R_large', 'R_bird', 'R_drone',
                'n_small', 'n_medium', 'n_large']
        with io.open('eval_val.csv', 'w', encoding='utf-8-sig', newline='') as f:
            f.write(','.join(keys) + '\n')
            for r in vrows:
                f.write(','.join(str(r.get(k, '')) for k in keys) + '\n')
        log('[VAL] 已写出 eval_val.csv')

    # ---------- 4) 跨域（可选） ----------
    if a.matis_dir and os.path.isdir(a.matis_dir):
        rows = []
        for run in a.pairs.split(','):
            run = run.strip()
            if not run:
                continue
            log('[XDOM] %s' % run)
            m = load(run)
            d = eval_bg(m, a.matis_dir, a.conf, a.iou, a.device)
            d['run'] = run
            rows.append(d)
            log('   有检出帧占比 %.2f%%（%d 张）' % (d['FPFR'] * 100, d['n_frames']))
        with io.open('eval_matis.csv', 'w', encoding='utf-8-sig', newline='') as f:
            f.write('run,n_frames,detect_rate,box_per_frame\n')
            for r in rows:
                f.write('%s,%d,%.4f,%.3f\n' % (r['run'], r['n_frames'], r['FPFR'], r['FP_per_frame']))
        log('[XDOM] 已写出 eval_matis.csv')

    log('')
    log('全部完成。产物: eval_bg.csv / eval_val.csv / eval_matis.csv / bg_eval\\ / bg_montage\\')


if __name__ == '__main__':
    main()

# -*- coding: utf-8 -*-
"""在包内自动定位 data.yaml（优先含 skyrecon_v4 且为 2 类 bird/drone 的那份）

用法:
  python tools\\find_data.py            # 打印最优路径，找不到则打印空行
  python tools\\find_data.py --root ..  # 指定搜索根
"""
import argparse
import glob
import io
import os


def score(path):
    s = 0
    low = path.lower().replace('\\', '/')
    if 'skyrecon_v4' in low:
        s += 100
    if '/work/data/' in low:
        s += 50
    try:
        txt = io.open(path, encoding='utf-8', errors='replace').read()
    except Exception:
        return -1
    if 'nc: 2' in txt or 'nc:2' in txt:
        s += 20
    if 'bird' in txt and 'drone' in txt:
        s += 20
    if 'airplane' in txt or 'helicopter' in txt:
        s -= 30
    if 'visdrone' in low:
        s -= 40
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=None)
    a = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    roots = []
    if a.root:
        roots.append(os.path.abspath(a.root))
    roots += [
        os.path.dirname(here),                    # work\skyrecon -> work
        os.path.join(os.path.dirname(here), 'data'),
        os.path.abspath(os.path.join(here, '..', '..')),   # 包根
    ]

    cands = set()
    for r in roots:
        if not os.path.isdir(r):
            continue
        cands.update(glob.glob(os.path.join(r, '**', 'data.yaml'), recursive=True))

    cands = sorted(cands, key=score, reverse=True)
    if not cands:
        print('')
        return
    best = cands[0]
    if score(best) <= 0:
        print('')
        return
    print(best)


if __name__ == '__main__':
    main()

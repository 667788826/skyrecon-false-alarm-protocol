# -*- coding: utf-8 -*-
"""修正 data.yaml 里的 path 为本机实际目录（跨机器搬运后必做）

用法:
  python tools/fix_data_yaml.py --dir work/data/skyrecon_v4
  python tools/fix_data_yaml.py --dir work/data/skyrecon_v4_nobg
  python tools/fix_data_yaml.py --root work/data          # 一次修全部子目录
"""
import argparse
import io
import os
import sys


def rewrite(ds_dir, verbose=True):
    ds_dir = os.path.abspath(ds_dir)
    yml = os.path.join(ds_dir, 'data.yaml')
    if not os.path.isfile(yml):
        if verbose:
            print('[skip] 没有 data.yaml:', ds_dir)
        return False
    # 读 nc/names（保留原值）
    nc, names = 2, '[bird, drone]'
    try:
        with io.open(yml, encoding='utf-8') as f:
            for line in f:
                s = line.strip()
                if s.startswith('nc:'):
                    nc = s.split(':', 1)[1].strip()
                elif s.startswith('names:'):
                    names = s.split(':', 1)[1].strip()
    except OSError:
        pass

    has_test = os.path.isdir(os.path.join(ds_dir, 'images', 'test'))
    lines = [
        'path: %s' % ds_dir.replace('\\', '/'),
        'train: images/train',
        'val: images/val',
    ]
    if has_test:
        lines.append('test: images/test')
    lines.append('nc: %s' % nc)
    lines.append('names: %s' % names)

    with io.open(yml, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(lines) + '\n')
    if verbose:
        try:
            rel = os.path.relpath(yml, os.getcwd())
        except ValueError:
            rel = yml
        print('[ok] %s -> path: %s' % (rel, ds_dir))
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default=None, help='单个数据集目录')
    ap.add_argument('--root', default=None, help='根目录，自动修所有一级子目录')
    a = ap.parse_args()

    if a.dir:
        ok = rewrite(a.dir)
        return 0 if ok else 1
    if a.root:
        root = os.path.abspath(a.root)
        n = 0
        for name in sorted(os.listdir(root)):
            sub = os.path.join(root, name)
            if os.path.isdir(sub) and os.path.isfile(os.path.join(sub, 'data.yaml')):
                rewrite(sub)
                n += 1
        print('共修正 %d 个数据集' % n)
        return 0
    ap.print_help()
    return 1


if __name__ == '__main__':
    sys.exit(main())

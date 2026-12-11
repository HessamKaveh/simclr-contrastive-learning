"""Command line:

    sensoraug show photo.jpg -o grid.png          # every corruption at severity 1-3 on your own image
    sensoraug apply photo.jpg low_light 3 -o dark.jpg
    sensoraug list
"""
import argparse
import sys

import numpy as np

from . import corruptions as C


def _read(path):
    import cv2
    im = cv2.imread(path)
    if im is None:
        sys.exit(f"sensoraug: cannot read image {path}")
    return im[:, :, ::-1].copy()


def _write(path, rgb):
    import cv2
    if not cv2.imwrite(path, np.ascontiguousarray(rgb[:, :, ::-1])):
        sys.exit(f"sensoraug: cannot write {path}")


def show(path, out, width=320, seed=0):
    import cv2
    x = _read(path)
    h = round(x.shape[0] * width / x.shape[1])
    x = cv2.resize(x, (width, h), interpolation=cv2.INTER_AREA)
    rows = []
    for n in C.ALL:
        tiles = [x] + [C.apply(x, n, s, np.random.default_rng(seed + s)) for s in (1, 2, 3)]
        row = np.concatenate(tiles, 1).copy()
        label = n + (" (held out)" if n in C.HELDOUT else "")
        cv2.putText(row, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(row, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        rows.append(row)
    _write(out, np.concatenate(rows, 0))
    print(f"wrote {out}: rows = corruptions, columns = original, severity 1, 2, 3")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="sensoraug", description="camera corruptions for robot vision")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("show", help="grid of all corruptions on one image")
    s.add_argument("image"); s.add_argument("-o", "--out", default="sensoraug_grid.jpg")
    s.add_argument("--width", type=int, default=320)
    a = sub.add_parser("apply", help="apply one corruption")
    a.add_argument("image"); a.add_argument("corruption", choices=C.ALL); a.add_argument("severity", type=int, choices=[1, 2, 3])
    a.add_argument("-o", "--out", required=True); a.add_argument("--seed", type=int, default=0)
    sub.add_parser("list", help="list corruptions")
    args = ap.parse_args(argv)
    if args.cmd == "show":
        show(args.image, args.out, args.width)
    elif args.cmd == "apply":
        _write(args.out, C.apply(_read(args.image), args.corruption, args.severity, np.random.default_rng(args.seed)))
        print(f"wrote {args.out}")
    else:
        for n in C.ALL:
            print(f"{n:15s} {'camera (used by SensorAugment)' if n in C.SENSOR else 'held out'}  levels {C.LEVELS[n]}")


if __name__ == "__main__":
    main()

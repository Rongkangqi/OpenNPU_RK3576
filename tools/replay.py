"""Generate a deterministic 640x480 YUYV test stream and person labels.
No live frames. Source files and hashes are the ones used by tools/people.py.
"""
# SPDX-License-Identifier: MIT
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
from people import sources

# Approximate visible person rectangles, manually marked on the two photos.
labels = {"bus": [(0, 550, 79, 868), (50, 398, 244, 900), (223, 406, 346, 858),
                  (670, 393, 810, 878)],
          "zidane": [(121, 201, 1153, 720), (747, 43, 1144, 720)]}


def yuyv(frame):
    r, g, b = np.asarray(frame, dtype=np.int32).transpose(2, 0, 1)
    y = ((66*r+129*g+25*b+128) >> 8)+16
    u = ((-38*r-74*g+112*b+128) >> 8)+128
    v = ((112*r-94*g-18*b+128) >> 8)+128
    out = np.empty((480, 320, 4), dtype=np.uint8)
    out[:, :, 0], out[:, :, 2] = y[:, ::2], y[:, 1::2]
    for c, plane in ((1, u), (3, v)):
        out[:, :, c] = (plane[:, ::2]+plane[:, 1::2]+1)//2
    return out.tobytes()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    d = p.parse_args().directory
    truth = []
    with (d/"people.yuyv").open("wb") as f:
        for name, boxes in labels.items():
            path = d/(name+".jpg")
            if hashlib.sha256(path.read_bytes()).hexdigest() != sources[name]:
                raise ValueError(name+" source differs")
            image = Image.open(path).convert("RGB")
            w, h = image.size
            ratio = min(640/w, 480/h)
            img = image.resize((round(w*ratio), round(h*ratio)), Image.Resampling.BILINEAR)
            for offset in (0, .5, 1):
                dx, dy = round(offset*(640-img.width)), round(offset*(480-img.height))
                frame = Image.new("RGB", (640, 480), (114,)*3)
                frame.paste(img, (dx, dy))
                for flip in (False, True):
                    f.write(yuyv(frame.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if flip else frame))
                    target = []
                    for a, b, u, v in boxes:
                        x1, x2 = (dx+ratio*a)/640, (dx+ratio*u)/640
                        if flip:
                            x1, x2 = 1-x2, 1-x1
                        target.append([x1, (dy+ratio*b)/480, x2, (dy+ratio*v)/480])
                    truth.append(dict(name=name, offset=offset, flip=flip, boxes=target))
    (d/"people.json").write_text(json.dumps(truth, indent=2)+"\n")
    print(len(truth), hashlib.sha256((d/"people.yuyv").read_bytes()).hexdigest())


if __name__ == "__main__":
    main()

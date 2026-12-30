# Task 2 - low, low+mid and low+mid+high level pipelines
import time
import cv2, numpy as np

COLOURS = {"white": (222, 226, 230), "yellow": (70, 205, 232), "pink": (185, 160, 235)}
CENTRES = [(26 + 17*i, 32 + 26*j) for j in range(2) for i in range(5)]   # mm

def make_strip(kind="ok", mm=0.15, light=1.0, glare=False, rng=None, uneven=0.0):
    """Simulated 120 x 90 mm view. kind: ok, missing, broken, wrong, pinhole"""
    rng = rng or np.random.default_rng()
    w, h = int(round(120/mm)), int(round(90/mm))
    img = np.full((h, w, 3), 40, np.uint8)
    P = lambda x, y: (int(round(x/mm*16)), int(round(y/mm*16)))
    R = lambda r: int(round(r/mm*16))
    cv2.rectangle(img, P(15, 15), P(105, 75), (140, 140, 140), -1, 8, 4)
    cv2.putText(img, "BATCH A12", (int(30/mm), int(46/mm)), 0, 0.15/mm, (90, 90, 90), 1)
    bad = rng.integers(10)
    for i, (x, y) in enumerate(CENTRES):
        x, y = x + rng.uniform(-.3, .3), y + rng.uniform(-.3, .3)
        if i == bad and kind == "missing":
            continue
        colour = COLOURS["white"]
        if i == bad and kind == "wrong":
            colour = COLOURS[["yellow", "pink"][rng.integers(2)]]
        cv2.circle(img, P(x, y), R(4), colour, -1, 8, 4)
        if i == bad and kind == "broken":
            a = rng.uniform(0, 6.28)
            cv2.circle(img, P(x + 4*np.cos(a), y + 4*np.sin(a)), R(rng.uniform(1.5, 2.5)),
                       (140, 140, 140), -1, 8, 4)
        if i == bad and kind == "pinhole":
            cv2.circle(img, P(x + rng.uniform(-2, 2), y + rng.uniform(-2, 2)), R(0.3),
                       (110, 110, 110), -1, 8, 4)
    f = img.astype(np.float32) * light
    f *= (1 + uneven*np.linspace(-1, 1, w, dtype=np.float32))[None, :, None]
    if glare:
        g = np.zeros((h, w), np.float32)
        c = (int(rng.uniform(25, 95)/mm), int(rng.uniform(25, 65)/mm))
        cv2.circle(g, c, int(3/mm), 120, -1)
        f += cv2.GaussianBlur(g, (0, 0), 1.0/mm)[..., None]
    f += rng.normal(0, 2, f.shape[:2])[..., None]
    return np.clip(f, 0, 255).astype(np.uint8)

def segment(img, mm):
    """mid level: tablet blobs as (area mm2, solidity, saturation)"""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.medianBlur(g, 3)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    foil = np.median(g[g > 70])                    # relative to foil brightness
    mask = np.uint8((g > 1.25*foil) | ((hsv[..., 1] > 60) & (g > 90))) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    blobs = []
    for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        area = cv2.contourArea(c) * mm*mm
        if area < 15:
            continue
        x, y, w, h = cv2.boundingRect(c)
        inside = np.zeros((h, w), np.uint8)
        cv2.drawContours(inside, [c - [x, y]], 0, 255, -1)
        sat = cv2.mean(hsv[y:y+h, x:x+w], inside)[1]
        solidity = cv2.contourArea(c) / max(cv2.contourArea(cv2.convexHull(c)), 1)
        blobs.append((area, solidity, sat))
    return blobs

def rule_decision(img, mm=0.15):
    b = segment(img, mm)
    if len(b) < 10:
        return "missing"
    if any(s > 60 for _, _, s in b):
        return "wrong"
    if any(a < 46 or a > 55 or so < 0.96 for a, so, _ in b):
        return "broken"
    return "ok"

def low_only(img):
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    dark = cv2.threshold(g, 160, 255, cv2.THRESH_BINARY_INV)[1]
    return "defective" if cv2.countNonZero(dark) > LIMIT else "ok"

def features(img):
    b = segment(img, 0.15)
    a, so, s = (np.array(v) for v in zip(*b)) if b else (np.zeros(1),)*3
    return np.float32([len(b)/10, a.min()/50, a.max()/50, so.min()*10, s.max()/100])

def dataset(n, seed):
    rng = np.random.default_rng(seed)
    data = []
    for i in range(n):
        kind = ["ok", "missing", "broken", "wrong"][i % 4]
        hard = i % 8 >= 4                       # glare and light change
        img = make_strip(kind, rng=rng, glare=hard,
                         light=rng.uniform(0.8, 1.1) if hard else 1.0)
        data.append((img, kind, hard))
    return data

train, test = dataset(400, 1), dataset(200, 2)
# limit for method A is learnt from good training strips
counts = [cv2.countNonZero(cv2.threshold(cv2.cvtColor(i, cv2.COLOR_BGR2GRAY), 160, 255,
          cv2.THRESH_BINARY_INV)[1]) for i, k, _ in train if k == "ok"]
LIMIT = np.percentile(counts, 95)
names = ["ok", "missing", "broken", "wrong"]
knn = cv2.ml.KNearest_create()
knn.train(np.array([features(i) for i, _, _ in train]), cv2.ml.ROW_SAMPLE,
          np.int32([names.index(k) for _, k, _ in train]))

def high(img):
    _, res, near, _ = knn.findNearest(features(img)[None], 5)
    return names[int(res[0, 0])], float(np.mean(near == res[0, 0]))   # label, confidence

print("method, accuracy all %, accuracy hard %, escapes %, ms/image, within 0.6 s")
for name, fn in (("A low", low_only), ("B low+mid", rule_decision),
                 ("C low+mid+high", lambda i: high(i)[0])):
    ok, hard_ok, esc, ms = [], [], [], []
    for img, kind, hard in test:
        t = time.perf_counter()
        p = fn(img)
        ms.append(1000*(time.perf_counter() - t))
        good = (p == "ok") == (kind == "ok") if name == "A low" else p == kind
        ok.append(good)
        if hard:
            hard_ok.append(good)
        if kind != "ok":
            esc.append(p == "ok")
    print(f"{name:15s} {100*np.mean(ok):6.1f} {100*np.mean(hard_ok):6.1f} "
          f"{100*np.mean(esc):6.1f} {np.mean(ms):7.2f}  {max(ms) < 600}")
print("Note: method A only gives ok/defective.")
print("""Stages: blur, cvtColor (low: image->image); threshold (low: image->binary);
findContours, area, hue (mid: image->features); rules/KNN (high: features->label)""")

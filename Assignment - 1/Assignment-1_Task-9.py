# Task 9 - three complete front-end configurations on the same (simulated) strips
# Storage: JPEG for A, lossless Bayer PNG of the strip area for B and C.
# Prices and the time budget are placeholders: replace with real quotes and measurements.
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

# cost and glare values are assumptions; fill in real vendor prices with sources
CONFIG = {
 "A budget":   dict(mm=0.1875, blur=1.6,  uneven=0.20, lo=0.7, hi=1.1, fmt=".jpg", cost=25000,  glare=0.3),
 "B balanced": dict(mm=0.075,  blur=0.04, uneven=0.02, lo=0.9, hi=1.05, fmt=".png", cost=150000, glare=0.05),
 "C premium":  dict(mm=0.04,   blur=0.02, uneven=0.01, lo=0.9, hi=1.05, fmt=".png16", cost=350000, glare=0.05),
}
KINDS = ["ok", "missing", "broken", "wrong", "pinhole"]

def acquire(c, kind, rng):
    img = make_strip(kind, mm=c["mm"], rng=rng, glare=rng.random() < c["glare"],
                     light=rng.uniform(c["lo"], c["hi"]), uneven=c["uneven"])
    k = max(1, int(round(c["blur"]/c["mm"])))
    img = cv2.blur(img, (k, 1))                               # motion blur
    if c["fmt"] == ".jpg":
        data = cv2.imencode(".jpg", img, [1, 75])[1]
        return cv2.imdecode(data, 1), len(data)
    raw = bayer_roi(img, c["mm"])
    if c["fmt"] == ".png16":                                  # 12-bit in uint16
        raw = raw.astype(np.uint16)*16 + rng.integers(0, 16, raw.shape, np.uint16)
    return img, len(cv2.imencode(".png", raw)[1])

def inspect(img, mm):
    """check each expected pocket (strip position is fixed to about 1 mm)"""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    foil = np.median(g[g > 70])
    mask = np.uint8((g > 1.25*foil) | ((hsv[..., 1] > 60) & (g > 90)))
    n = int(round(5.5/mm))
    for x, y in CENTRES:
        cx, cy = int(x/mm), int(y/mm)
        win = (slice(cy - n, cy + n), slice(cx - n, cx + n))
        cs = cv2.findContours(mask[win].copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
        c = max(cs, key=cv2.contourArea, default=None)
        if c is None or cv2.contourArea(c)*mm*mm < 15:
            return "missing"
        tab = np.zeros(mask[win].shape, np.uint8)
        cv2.drawContours(tab, [c], -1, 1, -1)
        if cv2.mean(hsv[win][..., 1], tab)[0] > 60:
            return "wrong"
        solidity = cv2.contourArea(c)/max(cv2.contourArea(cv2.convexHull(c)), 1)
        if cv2.contourArea(c)*mm*mm < 47 or solidity < 0.96:
            return "broken"
        k = int(round(0.9/mm)) | 1                           # small dark spot
        bh = cv2.morphologyEx(cv2.GaussianBlur(g[win], (0, 0), max(0.06/mm, 0.5)),
                              cv2.MORPH_BLACKHAT, np.ones((k, k), np.uint8))
        core = cv2.erode(tab, np.ones((int(1.4/mm) | 1,)*2, np.uint8))
        if np.count_nonzero((bh > 30) & (core > 0))*mm*mm > 0.05:
            return "pinhole"
    return "ok"

def bayer_roi(img, mm):
    """what is stored: raw Bayer mosaic (1 value per pixel) of the strip area"""
    r = img[int(14/mm):int(76/mm), int(14/mm):int(106/mm)]
    m = r[..., 1].copy()
    m[0::2, 0::2] = r[0::2, 0::2, 2]
    m[1::2, 1::2] = r[1::2, 1::2, 0]
    return m

print("config, escape %, false reject %, mean ms, max ms, within 0.6 s, TB/30 days, cost Rs")
for name, c in CONFIG.items():
    rng = np.random.default_rng(1)                            # same strips for all
    esc, fr, ms, size = [], [], [], []
    for i in range(200):
        kind = KINDS[i % 5]
        img, nbytes = acquire(c, kind, rng)
        t = time.perf_counter()
        p = inspect(img, c["mm"])
        ms.append(1000*(time.perf_counter() - t))
        size.append(nbytes)
        (fr if kind == "ok" else esc).append(p != "ok" if kind == "ok" else p == "ok")
    print(f"{name:11s} {100*np.mean(esc):5.1f} {100*np.mean(fr):5.1f} {np.mean(ms):7.1f} "
          f"{max(ms):7.1f}  {max(ms) < 600}  {np.mean(size)*3456000/1e12:5.2f}  {c['cost']}")

print("size error of a 90 mm strip raised 6 mm: uncalibrated %.2f mm, height-corrected ~0, "
      "telecentric ~0" % (90*(300/294 - 1)))
print("time budget ms (B): expose 0.1, transfer 50, process 100, decide 5, signal 20 "
      "(limit 600)")

# block diagram
stages = ["Scene (strip)", "Illumination", "Optics", "Sensor", "Sampling / quantization",
          "Digital image", "Low level", "Mid level", "High level", "Decision", "Reject gate"]
canvas = np.full((len(stages)*70 + 20, 420), 255, np.uint8)
for i, s in enumerate(stages):
    y = 20 + i*70
    cv2.rectangle(canvas, (60, y), (360, y + 45), 0, 2)
    cv2.putText(canvas, s, (75, y + 29), 0, 0.6, 0, 1, cv2.LINE_AA)
    if i < len(stages) - 1:
        cv2.arrowedLine(canvas, (210, y + 45), (210, y + 70), 0, 2, tipLength=0.3)
cv2.imwrite("task9_block_diagram.png", canvas)

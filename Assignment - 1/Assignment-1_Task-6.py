# Task 6 - sampling: compare three spatial resolutions (grayscale)
import cv2, time, numpy as np
cv2.setNumThreads(4)
M = 0.02                                   # master scene, mm per pixel
RES = {"0.3 MP": (640, 480), "2 MP": (1600, 1200), "6 MP": (3000, 2000)}
METHODS = {"NEAREST": cv2.INTER_NEAREST, "AREA": cv2.INTER_AREA}
rng = np.random.default_rng(1)

def patch(contrast):
    # 6 x 4.5 mm piece of tablet; contrast 0 means no defect
    img = np.full((225, 300), 200, np.uint8)
    if contrast:
        x, y = rng.uniform(-0.1, 0.1, 2)   # random position, mm
        c = (int((3 + x) / M * 16), int((2.25 + y) / M * 16))
        cv2.circle(img, c, int(0.2 / M * 16), 200 - contrast, -1, cv2.LINE_8, 4)
    return img

def sample(img, size, method, noise=3.0):
    w, h = size[0] // 20, size[1] // 20    # patch is 1/20 of the field of view
    s = cv2.resize(img, (w, h), interpolation=method).astype(np.float32)
    return s + rng.normal(0, noise, s.shape).astype(np.float32)

def score(s):
    pmm = s.shape[1] / 6.0                 # pixels per mm
    g = cv2.GaussianBlur(s, (0, 0), 0.1 * pmm)
    h, w = g.shape
    return float(np.median(g) - g[h//4:3*h//4, w//4:3*w//4].min())

def diameter(s, contrast):
    # equivalent diameter (mm) of the dark blob, threshold at half contrast
    b = np.uint8(s < np.median(s) - contrast / 2)
    n, _, st, _ = cv2.connectedComponentsWithStats(b)
    if n < 2:
        return 0.0
    area = st[1:, cv2.CC_STAT_AREA].max()
    px_area = (6.0 / s.shape[1]) * (4.5 / s.shape[0])
    return 2 * np.sqrt(area * px_area / np.pi)

print("Detection (1% false reject) and size error")
for name, size in RES.items():
    for mn, m in METHODS.items():
        out = []
        for contrast in (60, 10):
            good = [score(sample(patch(0), size, m)) for _ in range(2000)]
            limit = np.percentile(good, 99)
            hit = np.mean([score(sample(patch(contrast), size, m)) > limit
                           for _ in range(2000)])
            out.append(100 * hit)
        err = [abs(diameter(sample(patch(60), size, m), 60) - 0.4)
               for _ in range(1000)]
        print(f"{name:7s} {mn:8s} high {out[0]:5.1f}%  faint {out[1]:5.1f}%  "
              f"size error {np.mean(err):.3f} mm")

# aliasing and edge picture: tablet edge next to print lines of 0.3 mm period
scene = np.full((4500, 6000), 150, np.uint8)
cv2.circle(scene, (int(4 / M), int(4 / M)), int(3 / M), 220, -1)
xx = np.arange(int(8 / M), int(14 / M))
scene[int(1 / M):int(7 / M), xx] = np.where((xx * M % 0.3) < 0.15, 40, 230)
rows = []
for mn, m in METHODS.items():
    cells = []
    for name, size in RES.items():
        s = cv2.resize(scene, size, interpolation=m)
        c = s[:int(8 * size[1] / 90), :int(15 * size[0] / 120)]
        c = cv2.resize(c, (450, 240), interpolation=cv2.INTER_NEAREST)
        c = cv2.copyMakeBorder(c, 0, 40, 0, 12, 0, value=255)
        cv2.putText(c, f"{name} {mn}", (5, 270), 0, 0.8, 0, 2)
        cells.append(c)
    rows.append(np.hstack(cells))
cv2.imwrite("fig.png", np.vstack(rows))

print("Time per strip on the test computer (ms, median of 15)")
for name, (w, h) in RES.items():
    img = np.full((h, w), 40, np.uint8)
    cv2.rectangle(img, (w//8, h//6), (7*w//8, 5*h//6), 140, -1)
    for i in range(5):
        for j in range(2):
            cv2.circle(img, (int(w*(0.2 + 0.15*i)), int(h*(0.33 + 0.34*j))),
                       int(4 * w / 120), 215, -1)
    img = np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    tp, ts = [], []
    for _ in range(15):
        t = time.perf_counter()
        g = cv2.GaussianBlur(img, (5, 5), 0)
        _, b = cv2.threshold(g, 180, 255, cv2.THRESH_BINARY)
        cv2.connectedComponentsWithStats(b)
        cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, np.ones((15, 15), np.uint8))
        tp.append(time.perf_counter() - t)
        t = time.perf_counter()
        ok, png = cv2.imencode(".png", img)
        ts.append(time.perf_counter() - t)
    print(f"{name:7s} processing {1000*np.median(tp):6.1f}  "
          f"PNG save {1000*np.median(ts):6.1f}")

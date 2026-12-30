# Task 4 - 4, 8 and m-connectivity for tablet and chip counting
# Optional: python Assignment-1_Task-4.py --sam   (needs ultralytics)
# Note: m-connectivity removes duplicate diagonal PATHS, so it finds the same
# components as 8-connectivity.
import sys, time, cv2, numpy as np

def m_label(b):
    h, w = b.shape
    f = (b > 0).ravel().tolist()
    parent = list(range(h*w))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in np.flatnonzero(b.ravel() > 0).tolist():
        r, c = divmod(i, w)
        up = r > 0 and f[i - w]
        left = c > 0 and f[i - 1]
        nb = []
        if up: nb.append(i - w)
        if left: nb.append(i - 1)
        if r and c and f[i - w - 1] and not up and not left:
            nb.append(i - w - 1)
        if r and c < w - 1 and f[i - w + 1] and not up and not f[i + 1]:
            nb.append(i - w + 1)
        for j in nb:
            parent[find(i)] = find(j)
    areas = {}
    for i in np.flatnonzero(b.ravel() > 0).tolist():
        root = find(i)
        areas[root] = areas.get(root, 0) + 1
    return list(areas.values())

def areas(b, method):
    if method == "m":
        return m_label(b)
    _, _, s, _ = cv2.connectedComponentsWithStats(b, connectivity=int(method))
    return s[1:, cv2.CC_STAT_AREA].tolist()

def blank(): return np.zeros((100, 100), np.uint8)
patterns = {}
p = blank()
for i in range(20, 80): p[i, i] = 255
patterns["diagonal line (true 1)"] = p
p = blank(); p[20:40, 20:40] = 255; p[40:60, 40:60] = 255
patterns["corner touch (true 2)"] = p
p = blank(); p[20:60, 20] = 255; p[59, 20:60] = 255; p[58, 21] = 255
patterns["double path (true 1)"] = p
p = blank(); cv2.ellipse(p, (50, 50), (30, 30), 0, 90, 270, 255, 1)    # thin rim left
patterns["crescent (true 1)"] = p
p = blank(); cv2.circle(p, (28, 28), 20, 255, -1); cv2.circle(p, (54, 60), 20, 255, -1)
patterns["near touching (true 2)"] = p
p = blank(); p[np.random.default_rng(1).random(p.shape) < 0.02] = 255
patterns["noise only (true 0)"] = p

print("pattern: count by 4 / 8 / m")
for n, b in patterns.items():
    print(f"{n:26s}", [len(areas(b, m)) for m in "48m"])

# ten strip images: known number of tablets
rng = np.random.default_rng(2)
MM = 0.15
print("strip, true, 4, 8, m, ms(4), ms(8), ms(m)")
for k in range(10):
    truth = 10 - (k % 3 == 0)
    img = np.full((600, 800), 120, np.uint8)
    for i in range(truth):
        cx, cy = 170 + 115*(i % 5), 213 + 173*(i//5)
        cv2.circle(img, (cx, cy), 27, 220, -1)
    img = np.clip(img + rng.normal(0, 8, img.shape), 0, 255).astype(np.uint8)
    b = cv2.threshold(cv2.GaussianBlur(img, (3, 3), 0), 0, 255,
                      cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    counts, ms = [], []
    for m in "48m":
        t = time.perf_counter()
        a = areas(b, m)
        ms.append(1000*(time.perf_counter() - t))
        counts.append(sum(v > 500 for v in a))
    print(k + 1, truth, *counts, *[f"{v:.1f}" for v in ms])
    if k == 0:
        _, lab = cv2.connectedComponents(b, connectivity=8)
        cv2.imwrite("task4_labels.png", np.uint8(lab * (255 // max(lab.max(), 1))))

# distances on two tablets: diameter 8 mm, gap 2 mm
b = np.zeros((200, 300), np.uint8)
cv2.circle(b, (80, 100), 27, 255, -1)
cv2.circle(b, (147, 147), 27, 255, -1)
cs = [c[:, 0].astype(float) for c in cv2.findContours(b, 0, cv2.CHAIN_APPROX_NONE)[0]]
dist = {"De": lambda d: np.hypot(d[..., 0], d[..., 1]),
        "D4": lambda d: np.abs(d).sum(-1), "D8": lambda d: np.abs(d).max(-1)}
true_gap = (np.hypot(67, 47) - 54) * MM
print(f"measure, diameter mm (true {55*MM:.2f}), diagonal gap mm (true about {true_gap:.2f})")
for n, d in dist.items():
    dia = d(cs[0][:, None] - cs[0][None]).max() * MM
    gap = d(cs[0][:, None] - cs[1][None]).min() * MM
    print(n, f"{dia:.2f}  {gap:.2f}")
print("At 0.15 mm/pixel one pixel step is below 0.4 mm; De is the least direction dependent.")

if "--sam" in sys.argv:
    from ultralytics import SAM
    r = SAM("sam2_t.pt")(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))[0]
    cv2.imwrite("task4_sam.png", r.plot())
    print("SAM 2 masks:", len(r.masks))

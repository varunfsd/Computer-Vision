# Task 5 - simulation of three acquisition arrangements (grayscale)
import cv2
import numpy as np

PIX = 0.075          # mm per pixel (1600 px across 120 mm)
V = 400.0            # belt speed, mm/s
READOUT = 0.030      # assumed rolling-shutter frame readout, s

def px(mm):
    return int(round(mm / PIX))

def make_scene():
    # image x = along belt (90 mm), image y = across belt (120 mm)
    img = np.full((1600, 1200), 40, np.uint8)               # dark belt
    cv2.rectangle(img, (px(15), px(15)), (px(75), px(105)), 140, -1)  # strip
    for cx in (30, 60):                                     # 2 columns
        for cy in (24, 42, 60, 78, 96):                     # 5 rows
            cv2.circle(img, (px(cx), px(cy)), px(4), 215, -1)
    cv2.circle(img, (px(33.6), px(24)), px(0.2), 90, -1)    # 0.4 mm chip
    return img

def motion_blur(img, exposure):
    k = max(1, int(round(V * exposure / PIX)))              # blur in pixels
    return cv2.filter2D(img, -1, np.ones((1, k), np.float32) / k)

def rolling_shutter(img):
    out = np.zeros_like(img)
    line_time = READOUT / img.shape[0]
    for r in range(img.shape[0]):                           # each row is late
        shift = V * r * line_time / PIX
        M = np.float32([[1, 0, shift], [0, 1, 0]])
        out[r] = cv2.warpAffine(img[r:r+1], M, (img.shape[1], 1), borderValue=40)[0]
    return out

def line_scan(img, speed, encoder):
    line_rate = V / PIX                                     # lines per second
    cols, pos, t = [], 0.0, 0.0
    while pos < img.shape[1] * PIX:
        cols.append(img[:, int(pos / PIX)])                 # grab one line
        if encoder:
            pos += PIX                                      # trigger by distance
        else:
            pos += speed(t) / line_rate                     # trigger by clock
        t += 1.0 / line_rate
    return np.stack(cols, axis=1)

def tablet_size(img):
    # size of one tablet (no chip), returns (along, across) in mm
    _, b = cv2.threshold(img, 180, 255, cv2.THRESH_BINARY)
    n, _, s, c = cv2.connectedComponentsWithStats(b)
    big = [i for i in range(1, n) if s[i, cv2.CC_STAT_AREA] > 3000]
    i = max(big, key=lambda j: c[j][1])                     # bottom tablet
    return s[i, cv2.CC_STAT_WIDTH] * PIX, s[i, cv2.CC_STAT_HEIGHT] * PIX

def detection_test(contrast, exposure, trials=500, noise=2.0):
    # 0.4 mm dark spot on a tablet, drawn 8x larger for sub-pixel accuracy
    rng = np.random.default_rng(1)
    S = 8
    def score(defect):
        big = np.full((64 * S, 96 * S), 200, np.float32)
        if defect:
            ox, oy = rng.uniform(-0.5, 0.5, 2)              # sub-pixel position
            cv2.circle(big, (int((48 + ox) * S), int((32 + oy) * S)),
                       int(round(0.2 / PIX * S)), 200 - contrast, -1)
        k = max(1, int(round(V * exposure / PIX * S)))
        big = cv2.blur(big, (k, 1))
        im = cv2.resize(big, (96, 64), interpolation=cv2.INTER_AREA)
        im = im + rng.normal(0, noise, im.shape)
        im = cv2.GaussianBlur(np.float32(im), (0, 0), 1.5)
        roi = im[24:40, 24:72]
        return float(np.median(im) - roi.min())             # darkest point
    good = [score(False) for _ in range(trials)]
    limit = np.percentile(good, 99)                         # 1% false reject
    bad = [score(True) for _ in range(trials)]
    return np.mean(bad), 100 * np.mean(np.array(bad) > limit)

scene = make_scene()

# A: blur at three exposures
crops = []
for e in (0.0001, 0.001, 0.004):
    c = motion_blur(scene, e)[px(18):px(30), px(23):px(39)]
    c = cv2.resize(c, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    cv2.putText(c, f"{e*1000:g} ms", (10, 30), 0, 1, 255, 2)
    crops.append(c)
gap = np.full((crops[0].shape[0], 10), 255, np.uint8)
cv2.imwrite("fig1.png", np.hstack([crops[0], gap, crops[1], gap, crops[2]]))

def panel(images, names, name):
    h = max(i.shape[0] for i in images)
    out = []
    for im, t in zip(images, names):
        p = np.full((h + 90, im.shape[1] + 30), 255, np.uint8)
        p[:im.shape[0], 15:15 + im.shape[1]] = im
        cv2.putText(p, t, (25, h + 62), 0, 1.6, 0, 3)
        out.append(p)
    cv2.imwrite(name, np.hstack(out))

# rolling vs global shutter
panel([motion_blur(scene, 0.0001), rolling_shutter(motion_blur(scene, 0.001))],
      ["(B) global, 0.1 ms", "(A) rolling, 1 ms"], "fig2.png")

# C: line scan
sync = line_scan(scene, lambda t: V, True)
fast = line_scan(scene, lambda t: 1.1 * V, False)
vary = line_scan(scene, lambda t: V * (1 + 0.1 * np.sin(2*np.pi*t/0.1)), False)
panel([sync, fast, vary], ["encoder sync", "+10% speed", "varying 10%"], "fig3.png")

for n, im in [("sync", sync), ("+10%", fast),
              ("-10%", line_scan(scene, lambda t: 0.9 * V, False))]:
    print("line scan", n, "tablet along x across = %.2f x %.2f mm" % tablet_size(im))

# detection of a 0.4 mm defect, for low and higher noise
for noise in (2.0, 6.0):
    for contrast in (60, 10):
        for e in (0.0001, 0.001, 0.004):
            m, rate = detection_test(contrast, e, noise=noise)
            print(f"noise {noise:g}, contrast {contrast:2d}, {e*1000:g} ms: "
                  f"measured {m:.1f}, detected {rate:.1f}%")

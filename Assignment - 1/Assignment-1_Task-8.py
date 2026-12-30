# Task 8 - image formation: optics and lighting (simulated)
import cv2, numpy as np
rng = np.random.default_rng(1)
W, H, PITCH, F, Z = 1600, 1200, 0.0045, 16.0, 300.0   # px, px, mm, mm, mm
K = np.array([[F/PITCH, 0, W/2], [0, F/PITCH, H/2], [0, 0, 1]])
DIST = np.array([-0.15, 0, 0, 0, 0.0])                # assumed lens distortion

# ---------- geometry: ray of every (2x supersampled) pixel ----------
u, v = np.meshgrid((np.arange(2*W) + .5)/2 - .5, (np.arange(2*H) + .5)/2 - .5)
pts = np.float64(np.dstack([u, v])).reshape(-1, 1, 2)
ray = cv2.undistortPoints(pts, K, DIST).reshape(2*H, 2*W, 2).astype(np.float32)
del pts

def to_image(mask):
    img = np.where(mask, 220, 30).astype(np.uint8)
    return cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)

def board_view(rvec, tvec):                           # 10 x 8 squares of 10 mm
    R = cv2.Rodrigues(rvec)[0].astype(np.float32)
    d = np.dstack([ray, np.ones(ray.shape[:2], np.float32)])
    s = (R[:, 2] @ tvec) / (d @ R[:, 2])              # ray-plane intersection
    p = (d * s[..., None] - tvec.astype(np.float32)) @ R
    X, Y = p[..., 0], p[..., 1]
    on = (X > -10) & (X < 90) & (Y > -10) & (Y < 70)
    black = ((np.floor(X/10) + np.floor(Y/10)) % 2 == 0) & on
    return to_image(~black)

# ---------- checkerboard calibration ----------
obj = np.zeros((9*7, 3), np.float32)
obj[:, :2] = np.mgrid[0:9, 0:7].T.reshape(-1, 2) * 10
objs, imgs = [], []
for i in range(12):
    rvec = rng.uniform(-0.3, 0.3, 3)
    centre = np.array([rng.uniform(-15, 15), rng.uniform(-10, 10), Z])
    tvec = centre - cv2.Rodrigues(rvec)[0] @ np.array([40, 30, 0.])
    img = board_view(rvec, tvec)
    ok, c = cv2.findChessboardCorners(img, (9, 7))
    if ok:
        c = cv2.cornerSubPix(img, c, (7, 7), (-1, -1), (3, 30, 0.001))
        objs.append(obj)
        imgs.append(c)
rms, Kc, Dc, _, _ = cv2.calibrateCamera(objs, imgs, (W, H), None, None)
print(f"views {len(imgs)}, RMS {rms:.3f} px, fx {Kc[0,0]:.1f} (true {K[0,0]:.1f}), "
      f"k1 {Dc[0,0]:.3f} (true -0.150)")

# ---------- size measurement at two heights ----------
def scene(h, tele):
    # 8 mm disc near a corner, two 2 mm dots whose centres are 90 mm apart
    if tele:                                          # orthographic: h ignored
        X, Y = (u - W/2)*0.08, (v - H/2)*0.08
    else:
        X, Y = ray[..., 0]*(Z - h), ray[..., 1]*(Z - h)
    disc = (X - 45)**2 + (Y - 30)**2 <= 16
    dots = (((X - 45)**2 + (Y + 10)**2 <= 1) | ((X + 45)**2 + (Y + 10)**2 <= 1))
    return to_image(disc | dots)

def measure(img, mm_per_px, undistort):
    if undistort:
        img = cv2.undistort(img, Kc, Dc)
    soft = np.clip((img.astype(float) - 30)/190, 0, 1)
    _, lab, st, cen = cv2.connectedComponentsWithStats(np.uint8(img > 40))
    ids = sorted(range(1, len(st)), key=lambda i: st[i, 4])
    disc = soft[lab == ids[-1]].sum()
    diam = 2*np.sqrt(disc/np.pi) * mm_per_px
    length = np.linalg.norm(cen[ids[0]] - cen[ids[1]]) * mm_per_px
    return diam, length

print("Size measurement (true: disc 8.000 mm, length 90.000 mm)")
for h in (0, 6):
    rows = {"A": measure(scene(h, False), Z/K[0, 0], False),
            "B": measure(scene(h, False), (Z - h)/Kc[0, 0], True),
            "C": measure(scene(h, True), 0.08, False)}
    for n, (d, l) in rows.items():
        print(f"SIZE {n} {h} {d:.3f} {d-8:+.3f} {l:.3f} {l-90:+.3f}")

# ---------- photometric model f = i x r ----------
h2, w2 = 1200, 1600                                   # 0.075 mm per pixel
y, x = np.mgrid[:h2, :w2].astype(np.float32)
nx, ny = (x - w2/2)/(w2/2), (y - h2/2)/(h2/2)
light = {"A": 200*(1 + 0.22*nx + 0.10*ny - 0.12*ny**2),   # tube light (assumed)
         "B": 220*(1 - 0.03*(nx**2 + ny**2))}             # dome (assumed)
white = {k: np.clip(i*0.9 + rng.normal(0, 2, i.shape), 0, 255).astype(np.float32)
         for k, i in light.items()}
print("Illumination on white sheet")
for k, im in white.items():
    g = cv2.GaussianBlur(im, (0, 0), 10)
    print(f"ILL {k} {100*(g.max()-g.min())/(g.max()+g.min()):.1f} {g.std()/g.mean()*100:.1f}")
cv2.imwrite("maps.png", np.hstack([np.pad(cv2.resize(white[k], (400, 300)), 10,
            constant_values=255) for k in "AB"]).astype(np.uint8))

centres = [(cx, cy) for cx in (320, 560, 800, 1040, 1280) for cy in (400, 800)]
base = np.full((h2, w2), 0.65, np.float32)            # foil reflectance
for c in centres:
    cv2.circle(base, c, 53, 0.80, -1)
inner = [(x - cx)**2 + (y - cy)**2 < 47**2 for cx, cy in centres]

def capture(cfg, level, defects):
    r = base.copy()
    for (cx, cy), bad in zip(centres, defects):
        if bad:                                       # 0.4 mm dark pin-hole/chip
            off = rng.integers(-30, 31, 2)
            cv2.circle(r, (cx + int(off[0]), cy + int(off[1])), 3, 0.60, -1)
    img = light[cfg] * level * r
    gx, gy = centres[rng.integers(10)]                # specular glare spot
    peak = 110 if cfg == "A" else 12
    img += peak*np.exp(-((x - gx)**2 + (y - gy)**2)/(2*45.0**2))
    img += rng.normal(0, 3, img.shape)
    return np.clip(img, 0, 255).astype(np.float32)

def correct(img, method, cfg):
    if method == "flat":                              # flat-field correction
        return img / white[cfg] * white[cfg].mean()
    if method == "homo":                              # log f = log i + log r
        lg = np.log(img + 1)
        low = cv2.resize(lg, (200, 150), interpolation=cv2.INTER_AREA)
        low = cv2.resize(cv2.GaussianBlur(low, (0, 0), 10), (w2, h2))
        return np.exp(lg - low) * 128
    return img

print("Defect detection (100 strips = 1000 tablets)")
for lo, hi, tag in ((1.0, 1.0, "steady"), (0.8, 1.2, "varying")):
    for cfg in "AB":
        for method in ("raw", "flat", "homo"):
            rng = np.random.default_rng(5)
            ref = correct(capture(cfg, 1.0, [0]*10), method, cfg)
            T = 0.875 * np.median(np.concatenate([ref[m] for m in inner]))
            tp = fp = nd = ng = 0
            for _ in range(100):
                bad = rng.random(10) < 0.5
                img = capture(cfg, rng.uniform(lo, hi), bad)
                g = cv2.GaussianBlur(correct(img, method, cfg), (0, 0), 1.0)
                for m, b in zip(inner, bad):
                    found = np.count_nonzero(g[m] < T) >= 5
                    tp += found and b
                    fp += found and not b
                    nd += b
                    ng += not b
            print(f"DET {tag} {cfg} {method} {100*tp/nd:.1f} {100*fp/ng:.1f}")

# ---------- figures: calibration view, correction before and after ----------
rv = np.array([0.2, -0.25, 0.1])
tv = np.array([0, 0, Z]) - cv2.Rodrigues(rv)[0] @ np.array([40, 30, 0.])
cv2.imwrite("board.png", cv2.resize(board_view(rv, tv), (640, 480)))
rng = np.random.default_rng(3)
img = capture("A", 1.0, [1]*10)
cells = []
for method, name in (("raw", "before"), ("flat", "flat-field"), ("homo", "homomorphic")):
    out = correct(img, method, "A")
    if method == "homo":                          # rescale only for display
        out = out * np.median(img) / np.median(out)
    c = cv2.resize(np.clip(out, 0, 255).astype(np.uint8), (520, 390),
                   interpolation=cv2.INTER_AREA)
    c = cv2.copyMakeBorder(c, 0, 40, 5, 5, 0, value=255)
    cv2.putText(c, name, (10, 420), 0, 0.8, 0, 2)
    cells.append(c)
cv2.imwrite("corr.png", np.hstack(cells))

# Task 7 - quantization: 12, 8, 6, 5 and 4 bits (simulated images)
import cv2, numpy as np
rng = np.random.default_rng(1)
NOISE = 3.0                      # sensor noise + coating texture, 8-bit levels
BITS = (12, 8, 6, 5, 4)
yy, xx = np.mgrid[:128, :128]
R = np.hypot(xx - 64, yy - 64)   # tablet radius 53 px = 4 mm
DISC = R <= 53

def capture(crack, scale=1.0):
    # returns 12-bit raw (uint16) of one tablet, and the crack mask
    base = rng.uniform(195, 230)                  # tablet brightness
    img = np.full((128, 128), 140.0)              # foil
    img[DISC] = base - 30 * (R[DISC] / 53) ** 2   # smooth curved coating
    mask = np.zeros((128, 128), np.uint8)
    if crack:
        a = rng.uniform(0, np.pi)
        d = np.array([np.cos(a), np.sin(a)]) * 15   # about 2.3 mm long
        p, q = (64 - d).astype(int), (64 + d).astype(int)
        cv2.line(mask, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), 1, 3)
        img[mask == 1] -= rng.uniform(8, 12)      # crack contrast
    img += rng.normal(0, NOISE, img.shape)
    raw = np.clip(np.round(img * 16), 0, 4095).astype(np.uint16)
    if scale != 1.0:                              # lower spatial sampling
        raw = cv2.resize(raw, None, fx=scale, fy=scale,
                         interpolation=cv2.INTER_AREA)
    return raw, mask

def quantize(raw, bits):
    if bits == 12:
        return raw.astype(np.float32) / 16        # keep all 4096 levels
    img8 = (raw >> 4).astype(np.uint8)
    step = 2 ** (8 - bits)
    return (img8 // step * step).astype(np.float32)

# same result using a look-up table
lut = (np.arange(256) // 8 * 8).astype(np.uint8)
t = np.arange(256, dtype=np.uint8)
assert np.array_equal(cv2.LUT(t, lut).ravel(), t // 8 * 8)

def line_kernels(n):
    ks = []
    for a in np.arange(0, 180, 11.25):
        k = np.zeros((n, n), np.float32)
        c = n // 2
        dx, dy = c * np.cos(np.radians(a)), c * np.sin(np.radians(a))
        cv2.line(k, (int(round(c-dx)), int(round(c-dy))),
                 (int(round(c+dx)), int(round(c+dy))), 1, 1)
        ks.append(k / k.sum())
    return ks

def score(img, scale=1.0):
    # crack response: black-hat, then average along short lines
    g = cv2.GaussianBlur(img, (0, 0), 1.2 * scale)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(11*scale) | 1,) * 2)
    bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, k)
    n = g.shape[0]
    inner = np.hypot(*(np.mgrid[:n, :n] - n / 2)) < 45 * scale
    return max(cv2.filter2D(bh, -1, lk)[inner].max()
               for lk in line_kernels(int(21 * scale) | 1))

def contrast(img, mask):
    ring = (cv2.dilate(mask, np.ones((9, 9))) - mask == 1) & DISC
    return img[ring].mean() - img[mask == 1].mean()

def evaluate(bits, scale=1.0, n=1000):
    good = [score(quantize(capture(False, scale)[0], bits), scale) for _ in range(n)]
    limit = np.percentile(good, 99)               # 1% false reject
    hits, con = 0, []
    for _ in range(n):
        raw, mask = capture(True, scale)
        img = quantize(raw, bits)
        hits += score(img, scale) > limit
        if scale == 1.0:
            con.append(contrast(img, mask))
    return 100 * hits / n, con

print("Crack contrast and detection (1000 good + 1000 cracked)")
for b in BITS:
    rng = np.random.default_rng(1)                # same images for every depth
    rate, con = evaluate(b)
    raw, _ = capture(False)
    levels = len(np.unique(quantize(raw, b)[DISC]))
    print(f"BIT {b} {np.mean(con):.1f} {np.std(con):.2f} {rate:.1f} {levels}")

# colour difference against the 12-bit reference
print("Mean colour difference dE")
colours = {"white": (225, 228, 230), "yellow": (70, 205, 232),
           "pink": (185, 160, 235)}                # BGR
for b in BITS[1:]:
    step, out = 2 ** (8 - b), []
    for c in colours.values():
        ref = np.clip(np.array(c) + rng.normal(0, 4, (100, 100, 3)), 0, 255)
        q = (ref.astype(np.uint8) // step * step)
        lab = lambda a: cv2.cvtColor((a / 255).astype(np.float32), cv2.COLOR_BGR2LAB)
        out.append(np.linalg.norm(lab(ref) - lab(q), axis=2).mean())
    print(f"DE {b} " + " ".join(f"{v:.2f}" for v in out))

# lossless PNG size of a full 1600 x 1200 strip image and of the strip area
full = np.full((1200, 1600), 40.0)
full[200:1000, 200:1400] = 140                     # strip 1200 x 800 px
for cx in (320, 560, 800, 1040, 1280):
    for cy in (400, 800):
        y, x = np.ogrid[:1200, :1600]
        r2 = ((x - cx)**2 + (y - cy)**2) / 53**2
        full[r2 <= 1] = 215 - 30 * r2[r2 <= 1]
full += rng.normal(0, NOISE, full.shape)
raw = np.clip(np.round(full * 16), 0, 4095).astype(np.uint16)
kb = lambda a: len(cv2.imencode(".png", a)[1]) / 1000
print("PNG size in kB (full image, strip area only)")
for b in BITS:
    q = raw if b == 12 else quantize(raw, b).astype(np.uint8)
    print(f"PNG {b} {kb(q):.0f} {kb(q[200:1000, 200:1400]):.0f}")

# fixed raw size: fewer bits or fewer pixels?
print("Trade-off at about 0.96 MB raw per image")
for name, b, s in (("1600x1200, 4-bit", 4, 1.0), ("1132x848, 8-bit", 8, 0.7071)):
    rng = np.random.default_rng(1)
    print(f"TRADE {name}: detected {evaluate(b, s)[0]:.1f}%")

# figure: one cracked tablet at each bit depth
rng = np.random.default_rng(7)
raw, _ = capture(True)
disp12 = cv2.convertScaleAbs(raw, alpha=1 / 16)    # display of 12-bit raw
rows = []
for stretch in (False, True):
    cells = []
    for b in BITS:
        im = disp12 if b == 12 else quantize(raw, b).astype(np.uint8)
        if stretch:                                # contrast stretch 170-235
            im = np.clip((im.astype(float) - 170) * 255 / 65, 0, 255).astype(np.uint8)
        im = cv2.resize(im, (256, 256), interpolation=cv2.INTER_NEAREST)
        im = cv2.copyMakeBorder(im, 0, 36, 4, 4, 0, value=255)
        label = f"{b}-bit" + (" stretched" if stretch else "")
        cv2.putText(im, label, (10, 283), 0, 0.7, 0, 2)
        cells.append(im)
    rows.append(np.hstack(cells))
# third row: smooth coating without noise, to show false contouring
NOISE = 0.0
clean, _ = capture(False)
cells = []
for b in BITS:
    im = np.clip((quantize(clean, b) - 160) * 255 / 75, 0, 255).astype(np.uint8)
    im = cv2.resize(im, (256, 256), interpolation=cv2.INTER_NEAREST)
    im = cv2.copyMakeBorder(im, 0, 36, 4, 4, 0, value=255)
    cv2.putText(im, f"{b}-bit no noise", (10, 283), 0, 0.7, 0, 2)
    cells.append(im)
rows.append(np.hstack(cells))
cv2.imwrite("fig.png", np.vstack(rows))

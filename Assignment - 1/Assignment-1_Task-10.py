# Task 10 - adapting the front-end: 0.1 mm pin-holes, back-light cracks, 0.8 m/s
# Optional: python Assignment-1_Task-10.py --dino   (needs torch, internet for DINOv2)
# Note: aluminium foil is opaque, so tablet cracks can only be seen by back-light
# BEFORE the foil is sealed. Foil pin-holes can be back-lit on the sealed strip.
import sys, time, cv2, numpy as np
rng = np.random.default_rng(1)
V = 800.0                                                    # mm/s

S = {  # strategy: mm/pixel, bits, width px, height px, transmission camera
    "A retain+ROI": (0.075, 8, 1200, 800, False),
    "B new sampling": (0.033, 12, 2730, 1820, False),
    "C dual-side": (0.033, 8, 2730, 1820, True),
}
print("strategy, px on 0.1 mm, max exposure us (1 px blur), line rate kHz, MB/strip, MB/s")
for n, (mm, bits, w, h, tr) in S.items():
    mb = w*h*(2 if bits > 8 else 1)/1e6*(2 if tr else 1)
    print(f"{n:15s} {0.1/mm:4.1f} {1e6*mm/V:6.1f} {V/mm/1000:6.1f} {mb:6.1f} {4*mb:6.1f}")

def patch(mm, defect, backlit):
    """3 x 3 mm patch drawn at 0.005 mm then sampled"""
    img = np.full((600, 600), 30.0 if backlit else 150.0, np.float32)
    c = (int(rng.integers(200, 400)), int(rng.integers(200, 400)))
    if defect == "pinhole":                                   # 0.1 mm
        cv2.circle(img, c, 10, 210.0 if backlit else 110.0, -1)
    if defect == "crack" and backlit:                         # invisible in reflection
        cv2.line(img, (c[0] - 150, c[1]), (c[0] + 150, c[1] + 60), 90.0, 16)
    n = int(round(3/mm))
    out = cv2.resize(img, (n, n), interpolation=cv2.INTER_AREA)
    # exposure is chosen so that motion blur stays below 1 pixel
    out = cv2.blur(out, (2, 1))                              # worst case blur
    return out + rng.normal(0, 3 if backlit else 8, out.shape)   # foil is noisy

def score(img):
    g = cv2.GaussianBlur(np.float32(img), (0, 0), 0.7)
    return float(np.abs(g - np.median(g))[2:-2, 2:-2].max())

def detect(mm, defect, backlit, n=1000):
    limit = np.percentile([score(patch(mm, None, backlit)) for _ in range(n)], 99)
    return np.array([score(patch(mm, defect, backlit)) > limit for _ in range(n)])

print("strategy, pin-hole detected %, transmission-only crack detected %, ms/strip, "
      "within 375 ms")
for n, (mm, bits, w, h, tr) in S.items():
    pin, crack = detect(mm, "pinhole", False), detect(mm, "crack", False)
    if tr:                                                    # either view may detect
        pin = pin | detect(mm, "pinhole", True)
        crack = crack | detect(mm, "crack", True)
    frame = rng.integers(0, 256, (h, w), np.uint8)
    t = time.perf_counter()
    for _ in range(2 if tr else 1):
        g = cv2.GaussianBlur(frame, (3, 3), 0)
        cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, np.ones((9, 9), np.uint8))
        cv2.connectedComponentsWithStats(np.uint8(g > 200))
    ms = 1000*(time.perf_counter() - t)
    print(f"{n:15s} {100*pin.mean():6.1f} {100*crack.mean():6.1f} {ms:7.1f}  {ms < 375}")
print("30-day raw storage is MB/strip x 3,456,000: check it against 2 TB; keep only "
      "compressed ROIs.")

# ---------- few-shot classification of new defect types (nearest prototype) ----------
def sample(kind):
    img = np.full((64, 64), 180.0)
    p = lambda: (int(rng.integers(12, 52)), int(rng.integers(12, 52)))
    if kind == "scratch": cv2.line(img, p(), p(), 130.0, 2)
    if kind == "stain": cv2.circle(img, p(), int(rng.integers(5, 10)), 150.0, -1)
    return np.clip(img + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)

def simple(img):
    d = np.uint8(cv2.GaussianBlur(img, (5, 5), 0) < 168)
    ys, xs = np.nonzero(d)
    if len(xs) < 3:
        return np.zeros(3)
    (_, (a, b), _) = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))
    return np.array([len(xs)/200, max(a, b)/20, len(xs)/max(a*b, 1)])

embed = simple
if "--dino" in sys.argv:
    import torch
    net = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").eval()
    mean = np.array([0.485, 0.456, 0.406]); std = np.array([0.229, 0.224, 0.225])
    def embed(img):
        x = cv2.resize(cv2.cvtColor(img, cv2.COLOR_GRAY2RGB), (224, 224))/255.0
        x = torch.from_numpy(((x - mean)/std).astype(np.float32)).permute(2, 0, 1)[None]
        with torch.no_grad():
            return net(x)[0].numpy()

kinds = ["ok", "scratch", "stain"]
test = [(k, embed(sample(k))) for k in kinds for _ in range(100)]
print("shots, accuracy %, false accept %, false reject %")
for shots in (1, 5, 10):
    proto = {k: np.mean([embed(sample(k)) for _ in range(shots)], 0) for k in kinds}
    pred = [(k, min(kinds, key=lambda c: np.linalg.norm(f - proto[c]))) for k, f in test]
    print(shots, f"{100*np.mean([a == b for a, b in pred]):.1f}",
          f"{100*np.mean([b == 'ok' for a, b in pred if a != 'ok']):.1f}",
          f"{100*np.mean([b != 'ok' for a, b in pred if a == 'ok']):.1f}")

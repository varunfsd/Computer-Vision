# Task 3 - tablet colour check in BGR, HSV and L*a*b*
# Optional: python Assignment-1_Task-3.py --cnn   (ResNet-18 features; needs torch, torchvision)
import sys, time, cv2, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLOURS = {"white": (222, 226, 230), "yellow": (70, 205, 232), "pink": (185, 160, 235)}
rng = np.random.default_rng(1)

def tablet(name, light):
    img = np.full((64, 64, 3), 140.0)
    cv2.circle(img, (32, 32), 27, [float(c + rng.normal(0, 6)) for c in COLOURS[name]], -1)
    cv2.circle(img, (int(rng.integers(20, 44)), 24), 4, (255, 255, 255), -1)   # highlight
    img = img*light + rng.normal(0, 3, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)

mask = np.zeros((64, 64), bool)
yy, xx = np.ogrid[:64, :64]
mask[(xx - 32)**2 + (yy - 32)**2 < 24**2] = True

def feat(img, space):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    use = mask & (hsv[..., 2] < 250)                        # drop highlights
    if space == "BGR":
        return img[use].mean(0)
    if space == "HSV":                                      # hue as an angle (wrap)
        h = hsv[..., 0][use] * np.pi/90
        s = hsv[..., 1][use] / 255.0
        return 100*np.array([np.mean(s*np.cos(h)), np.mean(s*np.sin(h))])
    lab = cv2.cvtColor(img.astype(np.float32)/255, cv2.COLOR_BGR2LAB)
    return lab[use][:, 1:].mean(0)                          # a*, b*

levels = {"bright": 1.0, "dim": 0.6}
data = {l: [(n, tablet(n, k)) for n in COLOURS for _ in range(15)] for l, k in levels.items()}
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
print("space, accuracy bright %, accuracy dim %, us/tablet  (reference = bright)")
for ax, space in zip(axes, ("BGR", "HSV", "Lab")):
    ref = {n: np.mean([feat(i, space) for m, i in data["bright"] if m == n], 0) for n in COLOURS}
    acc, t = [], time.perf_counter()
    for l in levels:
        pred = [min(ref, key=lambda n: np.linalg.norm(feat(i, space) - ref[n])) for _, i in data[l]]
        acc.append(100*np.mean([p == n for p, (n, _) in zip(pred, data[l])]))
    us = 1e6*(time.perf_counter() - t)/90
    print(f"{space}  {acc[0]:.1f}  {acc[1]:.1f}  {us:.0f}")
    for l, fill in (("bright", "black"), ("dim", "none")):
        for n, mark in zip(COLOURS, "os^"):
            f = np.array([feat(i, space) for m, i in data[l] if m == n])
            ax.scatter(f[:, -2], f[:, -1], marker=mark, facecolors=fill, edgecolors="black",
                       label=f"{n} {l}")
    ax.set_title(space)
axes[0].legend(fontsize=7)
plt.tight_layout(); plt.savefig("task3_scatter.png", dpi=150)

img = data["bright"][0][1]
print("shape", img.shape, "dtype", img.dtype, "| pixel at x=40, y=10 is img[10, 40] =", img[10, 40])
M, N = 1200, 1600
print(f"b = M x N x k = {M*N*24} bits = {M*N*3/1e6:.2f} MB for a colour image")
a, b = np.uint8([[200]]), np.uint8([[100]])
print("cv2.add:", cv2.add(a, b)[0, 0], "| numpy +:", (a + b)[0, 0])
for h in (2, 178):
    px = cv2.cvtColor(np.uint8([[[h, 150, 230]]]), cv2.COLOR_HSV2BGR)
    print(f"hue {h} gives BGR {px[0,0]} (nearly the same pink-red: hue wraps at 180)")
print("BGR read as RGB, yellow becomes:", COLOURS["yellow"][::-1], "(looks blue-cyan)")

if "--cnn" in sys.argv:
    import torch, torchvision as tv
    w = tv.models.ResNet18_Weights.DEFAULT
    net = tv.models.resnet18(weights=w).eval(); net.fc = torch.nn.Identity()
    prep = w.transforms()
    emb = lambda i: net(prep(torch.from_numpy(i[..., ::-1].copy()).permute(2, 0, 1))[None])[0]
    with torch.no_grad():
        ref = {n: torch.stack([emb(i) for m, i in data["bright"] if m == n]).mean(0) for n in COLOURS}
        for l in levels:
            ok = [min(ref, key=lambda n: float((emb(i) - ref[n]).norm())) == m for m, i in data[l]]
            print("ResNet-18", l, f"{100*np.mean(ok):.1f}%")

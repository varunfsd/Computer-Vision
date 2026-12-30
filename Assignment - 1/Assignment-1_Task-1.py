# Task 1 - manual, enhancement-aided and automated inspection
# Usage:  python Assignment-1_Task-1.py                 (make images + automated run)
#         python Assignment-1_Task-1.py grade NAME 1    (manual, round 1; keys o / d)
#         python Assignment-1_Task-1.py aided NAME 1    (enhanced view)
#         python Assignment-1_Task-1.py report          (kappa and timing)
#         python Assignment-1_Task-1.py vlm             (needs torch, transformers, pillow)
# Put your own photos in task1_images/ (names like 01_ok.png, 02_missing.png)
import csv, glob, os, sys, time, itertools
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

DIR, LOG = "task1_images", "task1_decisions.csv"

def make_images():
    os.makedirs(DIR, exist_ok=True)
    if glob.glob(f"{DIR}/*.png"):
        return
    rng = np.random.default_rng(1)
    for i in range(32):
        kind = ["ok", "missing", "broken", "wrong"][i % 4]
        cv2.imwrite(f"{DIR}/{i:02d}_{kind}.png", make_strip(kind, rng=rng, glare=i % 3 == 0))

def save(rows):
    new = not os.path.exists(LOG)
    with open(LOG, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["method", "rater", "round", "image", "decision", "seconds"])
        w.writerows(rows)

def enhance(img):
    ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    ycc[..., 0] = cv2.equalizeHist(ycc[..., 0])
    return cv2.resize(cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR), None, fx=1.5, fy=1.5)

def grade(method, rater, rnd):
    files = sorted(glob.glob(f"{DIR}/*.png"))
    np.random.default_rng(int(rnd) + sum(map(ord, rater))).shuffle(files)
    for n, p in enumerate(files):
        img = cv2.imread(p)
        if method == "aided":
            img = enhance(img)
        cv2.imshow("o = OK, d = defective, q = quit", img)    # file name stays hidden
        t = time.time()
        key = 0
        while key not in (ord("o"), ord("d"), ord("q")):
            key = cv2.waitKey(0) & 0xFF
        if key == ord("q"):
            break
        save([[method, rater, rnd, os.path.basename(p),
               "ok" if key == ord("o") else "defective", round(time.time() - t, 3)]])
    cv2.destroyAllWindows()

def automated():
    for rnd in (1, 2):
        rows = []
        for p in sorted(glob.glob(f"{DIR}/*.png")):
            img = cv2.imread(p)
            t = time.perf_counter()
            d = "ok" if rule_decision(img) == "ok" else "defective"
            rows.append(["auto", "rules", rnd, os.path.basename(p), d,
                         round(time.perf_counter() - t, 5)])
        save(rows)

def kappa(a, b):
    keys = sorted(set(a) & set(b))
    if not keys:
        return float("nan")
    x = np.array([a[k] == "defective" for k in keys])
    y = np.array([b[k] == "defective" for k in keys])
    po = np.mean(x == y)
    pe = x.mean()*y.mean() + (1 - x.mean())*(1 - y.mean())
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)

def report():
    runs, secs = {}, {}
    for r in csv.DictReader(open(LOG)):
        key = (r["method"], r["rater"], r["round"])
        runs.setdefault(key, {})[r["image"]] = r["decision"]
        secs.setdefault(key, {})[r["image"]] = float(r["seconds"])
    print("run, accuracy %, s/strip, strips/s")
    for k, d in runs.items():
        acc = 100*np.mean([(v == "ok") == ("_ok" in n) for n, v in d.items()])
        t = np.mean(list(secs[k].values()))
        print(k, f"{acc:.1f}  {t:.4f}  {1/max(t, 1e-6):.1f}")
    print("Cohen's kappa (same method)")
    for a, b in itertools.combinations(runs, 2):
        if a[0] == b[0]:
            kind = "intra-rater" if a[1] == b[1] else "inter-rater"
            if a[1] == b[1] or a[2] == b[2]:
                print(kind, a, b, f"{kappa(runs[a], runs[b]):.2f}")

def vlm():
    # validation of a small vision-language model on 10 images, run twice
    from PIL import Image
    from transformers import AutoProcessor, LlavaForConditionalGeneration
    name = "llava-hf/llava-interleave-qwen-0.5b-hf"
    proc = AutoProcessor.from_pretrained(name)
    model = LlavaForConditionalGeneration.from_pretrained(name)
    prompt = ("This blister strip must have 10 whole white tablets. "
              "Answer OK or DEFECTIVE, then give one reason.")
    chat = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    text = proc.apply_chat_template(chat, add_generation_prompt=True)
    for rnd in (1, 2):
        for p in sorted(glob.glob(f"{DIR}/*.png"))[:10]:
            inp = proc(images=Image.open(p).convert("RGB"), text=text, return_tensors="pt")
            t = time.time()
            out = model.generate(**inp, max_new_tokens=40, do_sample=False)
            ans = proc.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
            d = "defective" if "DEFECT" in ans.upper() else "ok"
            save([["vlm", "llava", rnd, os.path.basename(p), d, round(time.time() - t, 3)]])
            print(os.path.basename(p), ans)

make_images()
args = sys.argv[1:]
if not args:
    if os.path.exists(LOG):                     # keep human grades, redo automated
        keep = [r for r in csv.reader(open(LOG)) if r[0] != "auto"]
        csv.writer(open(LOG, "w", newline="")).writerows(keep)
    automated(); report()
elif args[0] in ("grade", "aided"):
    grade("manual" if args[0] == "grade" else "aided", args[1], args[2])
elif args[0] == "vlm":
    vlm()
else:
    report()

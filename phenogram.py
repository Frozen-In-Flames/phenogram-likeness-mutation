#!/usr/bin/env python3
"""Phenogram mutation system for Frozen In Flames image stage.

A phenogram is a normalized genome vector describing one likeness/emblem
state: SDF scene traits (form, ice/fire balance, color, camera, light)
plus provenance (source asset + hash + likeness label). Phenograms can be
mutated (small trait perturbation), crossed over, and interpolated, so
states morph into each other deterministically.

Honest scope: rendering today is the owned procedural SDF pipeline
(abstract ice/fire emblem). Twin-render phenograms encode view/framing/
environment traits of the Blender v4 renders as proxy state descriptors;
they do not encode facial geometry and produce no photoreal likeness.
Likeness of twin assets: disputed, not 100%. Bar remains 100%.
"""
import hashlib, json, math, os
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))

# trait: (min, max, default-normalized) ; genome values always in [0,1]
TRAITS = {
    "ice":            (0.0, 1.2, 0.83),
    "fire":           (0.0, 1.2, 0.83),
    "twist":          (0.5, 4.0, 0.43),
    "hue_shift":      (-0.25, 0.25, 0.5),
    "cam_z":          (2.8, 4.6, 0.5),
    "glow":           (0.2, 1.6, 0.5),
    "core_radius":    (0.45, 0.95, 0.54),
    "ring_radius":    (0.8, 1.35, 0.45),
    "ring_tube":      (0.18, 0.5, 0.5),
    "displacement":   (0.0, 0.22, 0.45),
    "tilt":           (0.3, 1.3, 0.55),
    "yaw":            (-1.2, 1.2, 0.5),
    "fresnel":        (0.0, 1.2, 0.46),
    "light_angle":    (-1.5, 1.5, 0.65),
    "smooth_union":   (0.1, 0.8, 0.5),
    "void_depth":     (0.0, 1.0, 0.5),
}
NAMES = list(TRAITS)

def decode(genome):
    return {n: TRAITS[n][0] + float(g) * (TRAITS[n][1] - TRAITS[n][0])
            for n, g in zip(NAMES, genome)}

def encode_params(params):
    g = []
    for n in NAMES:
        lo, hi, dflt = TRAITS[n]
        v = params.get(n, lo + dflt * (hi - lo))
        g.append(min(1.0, max(0.0, (v - lo) / (hi - lo))))
    return g

def phenogram(name, genome, source=None, likeness="none - abstract procedural"):
    return {
        "schema": "fif-phenogram/1",
        "name": name,
        "traits": NAMES,
        "genome": [round(float(x), 6) for x in genome],
        "params": {k: round(v, 6) for k, v in decode(genome).items()},
        "source": source,
        "likeness": likeness,
        "genome_sha256": hashlib.sha256(
            json.dumps([round(float(x), 6) for x in genome]).encode()).hexdigest(),
    }

# ---- operators (deterministic given seed) ----
def mutate(genome, seed, rate=0.35, sigma=0.08):
    rng = np.random.default_rng(seed)
    g = np.array(genome, dtype=np.float64)
    mask = rng.random(len(g)) < rate
    g = g + mask * rng.normal(0, sigma, len(g))
    return np.clip(g, 0, 1).tolist()

def crossover(a, b, seed, blend=0.5):
    """Uniform trait pick, then partial blend toward the other parent."""
    rng = np.random.default_rng(seed)
    a, b = np.array(a), np.array(b)
    pick = rng.random(len(a)) < 0.5
    child = np.where(pick, a, b)
    child = child * (1 - blend * 0.5) + np.where(pick, b, a) * (blend * 0.5)
    return np.clip(child, 0, 1).tolist()

def interpolate(a, b, steps, easing="smoothstep"):
    out = []
    for i in range(steps):
        t = i / max(1, steps - 1)
        if easing == "smoothstep":
            t = t * t * (3 - 2 * t)
        out.append((np.array(a) * (1 - t) + np.array(b) * t).tolist())
    return out

# ---- renderer: same SDF family as generate.py, genome-driven ----
def _rot(p, a, axis):
    c, s = np.cos(a), np.sin(a); q = p.copy()
    if axis == 1:
        q[..., 0] = c*p[..., 0] + s*p[..., 2]; q[..., 2] = -s*p[..., 0] + c*p[..., 2]
    else:
        q[..., 1] = c*p[..., 1] - s*p[..., 2]; q[..., 2] = s*p[..., 1] + c*p[..., 2]
    return q

def _sdf(p, par):
    p = _rot(p, par["yaw"], 1)
    p = _rot(p, par["tilt"], 0)
    q = _rot(p, par["twist"] * 0.35, 1)
    ang = np.arctan2(q[..., 2], q[..., 0])
    q = _rot(q, np.sin(ang * 3.0) * 0.18, 0)
    ring = np.stack([np.sqrt(q[..., 0]**2 + q[..., 2]**2) - par["ring_radius"],
                     q[..., 1]], -1)
    d_torus = np.sqrt((ring**2).sum(-1)) - par["ring_tube"]
    disp = par["displacement"] * np.sin(5*p[..., 0]) * np.sin(5*p[..., 1]) * np.sin(5*p[..., 2])
    d_sphere = np.sqrt((p**2).sum(-1)) - par["core_radius"] - disp
    k = par["smooth_union"]
    h = np.clip(0.5 + 0.5 * (d_torus - d_sphere) / k, 0, 1)
    return (1-h)*d_torus + h*d_sphere - k*h*(1-h), h

def render_genome(genome, size=256):
    par = decode(genome)
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float64)
    uv = np.stack([(xs/size - 0.5)*2, (0.5 - ys/size)*2], -1)
    ro = np.array([0.0, 0.35, par["cam_z"]])
    rd = np.concatenate([uv, -np.ones(uv.shape[:2])[..., None]*1.6], -1)
    rd /= np.linalg.norm(rd, axis=-1, keepdims=True)
    t = np.zeros(uv.shape[:2]); hit = np.zeros(uv.shape[:2], bool)
    glow_acc = np.zeros(uv.shape[:2])
    for _ in range(80):
        p = ro + rd * t[..., None]
        d, _ = _sdf(p, par)
        glow_acc += np.exp(-np.abs(d) * 6.0) * 0.012
        t = np.where(hit, t, t + np.maximum(d, 0.002))
        hit |= (d < 0.0015) & (t < 12)
        if hit.all():
            break
    p = ro + rd * t[..., None]; eps = 0.002
    n = np.stack([_sdf(p+np.array([eps,0,0]), par)[0] - _sdf(p-np.array([eps,0,0]), par)[0],
                  _sdf(p+np.array([0,eps,0]), par)[0] - _sdf(p-np.array([0,eps,0]), par)[0],
                  _sdf(p+np.array([0,0,eps]), par)[0] - _sdf(p-np.array([0,0,eps]), par)[0]], -1)
    n /= (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9)
    _, blend = _sdf(p, par)
    la = par["light_angle"]
    light = np.array([math.sin(la), 0.8, math.cos(la)]); light /= np.linalg.norm(light)
    diff = np.clip((n * light).sum(-1), 0, 1)
    fres = np.power(1 - np.clip(-(n * rd).sum(-1), 0, 1), 3)
    hs = par["hue_shift"]
    ice_col = np.array([0.45+hs, 0.75, 1.0-hs]) * par["ice"] + np.array([0.1, 0.1, 0.15])
    fire_col = np.array([1.0, 0.42+hs, 0.08]) * par["fire"] + np.array([0.12, 0.04, 0.02])
    base = fire_col*(1-blend[..., None]) + ice_col*blend[..., None]
    col = base*(0.18 + 0.85*diff[..., None]) + fres[..., None]*np.array([0.5, 0.7, 1.0])*par["fresnel"]
    bg = (np.array([0.015, 0.02, 0.045]) * (1.2 - par["void_depth"])
          + glow_acc[..., None] * np.array([0.9, 0.45, 0.15]) * par["glow"])
    img = np.where(hit[..., None], col, bg)
    img = np.clip(img / (1 + img) * 1.9, 0, 1)
    return (img * 255).astype(np.uint8)

# ---- encode existing states ----
def encode_samples():
    path = os.path.join(HERE, "samples", "samples.json")
    if not os.path.exists(path):
        base = dict(ice=1.0, fire=1.0, twist=2.0, glow=0.9)
        return [phenogram(f"sample-{i:02d}", encode_params({**base, "yaw": -0.6 + 0.4*i, "hue_shift": -0.1 + 0.07*i}))
                for i in range(4)]
    rows = json.load(open(path))
    return [phenogram(r["file"].replace(".png", ""), encode_params(r["params"]),
                      source={"file": f"samples/{r['file']}", "sha256": r["sha256"],
                              "prompt": r["prompt"]},
                      likeness=r["likeness"]) for r in rows]

# Twin view/framing/environment traits (proxy state descriptors, not face geometry)
TWIN_STATES = {
    "v4_head_front":  dict(yaw=0.0, tilt=0.85, cam_z=3.1, ice=0.75, fire=0.55, glow=0.7),
    "v4_head_threeq": dict(yaw=0.65, tilt=0.85, cam_z=3.1, ice=0.75, fire=0.65, glow=0.8),
    "v4_head_profile":dict(yaw=1.15, tilt=0.85, cam_z=3.1, ice=0.7, fire=0.6, glow=0.7),
    "v4_full_front":  dict(yaw=0.0, tilt=0.95, cam_z=4.3, ice=1.0, fire=1.0, glow=1.1,
                           core_radius=0.6, ring_radius=1.2),
}

def encode_twins():
    mpath = os.path.join(HERE, "dataset", "manifest.json")
    if not os.path.exists(mpath):
        return [phenogram(name, encode_params(traits),
                          source={"encoding": "view/framing/environment proxy traits; no facial geometry"},
                          likeness="likeness disputed, not 100%")
                for name, traits in TWIN_STATES.items()]
    man = json.load(open(mpath))
    by_role = {a["path"].split("/")[-1].replace(".png", ""): a
               for a in man["assets"] if a["path"].endswith(".png")}
    out = []
    for name, traits in TWIN_STATES.items():
        a = by_role.get(name, {})
        out.append(phenogram(name, encode_params(traits),
                             source={"file": a.get("path"), "sha256": a.get("sha256"),
                                     "role": a.get("role"),
                                     "encoding": "view/framing/environment proxy traits; no facial geometry"},
                             likeness="likeness disputed, not 100%"))
    return out

def _save(arr, path):
    Image.fromarray(arr).save(path)
    return hashlib.sha256(open(path, "rb").read()).hexdigest()

def contact_sheet(frames, path, cols=None):
    cols = cols or len(frames)
    h, w = frames[0].shape[:2]
    rows = math.ceil(len(frames) / cols)
    sheet = np.zeros((rows*h, cols*w, 3), np.uint8)
    for i, f in enumerate(frames):
        sheet[(i//cols)*h:(i//cols+1)*h, (i % cols)*w:(i % cols+1)*w] = f
    return _save(sheet, path)

def demo(size=224):
    outdir = os.path.join(HERE, "phenograms")
    os.makedirs(outdir, exist_ok=True)
    samples, twins = encode_samples(), encode_twins()
    library = samples + twins
    report = {"schema": "fif-phenogram/1", "traits": NAMES,
              "library": library, "sequences": {}}

    # 1) morph between likeness states: twin head front -> twin full front
    a, b = twins[0]["genome"], twins[3]["genome"]
    frames, hashes = [], []
    for i, g in enumerate(interpolate(a, b, 7)):
        arr = render_genome(g, size); frames.append(arr)
        hashes.append(_save(arr, os.path.join(outdir, f"morph-twin-{i:02d}.png")))
    sheet = contact_sheet(frames, os.path.join(outdir, "morph-twin-strip.png"))
    report["sequences"]["morph_twin_front_to_full"] = {
        "from": twins[0]["name"], "to": twins[3]["name"], "frames": 7,
        "frame_sha256": hashes, "strip_sha256": sheet,
        "likeness": "likeness disputed, not 100%; abstract procedural morph, no photoreal likeness"}

    # 2) mutation walk from sample-00 (deterministic seed chain)
    g, frames, hashes = samples[0]["genome"], [], []
    for i in range(5):
        arr = render_genome(g, size); frames.append(arr)
        hashes.append(_save(arr, os.path.join(outdir, f"mutate-{i:02d}.png")))
        g = mutate(g, seed=20261219 + i)
    sheet = contact_sheet(frames, os.path.join(outdir, "mutate-strip.png"))
    report["sequences"]["mutation_walk_sample00"] = {
        "seed_base": 20261219, "rate": 0.35, "sigma": 0.08, "frames": 5,
        "frame_sha256": hashes, "strip_sha256": sheet}

    # 3) crossover: twin three-quarter x sample-02, plus both parents
    child = crossover(twins[1]["genome"], samples[2]["genome"], seed=42)
    frames = [render_genome(twins[1]["genome"], size),
              render_genome(child, size),
              render_genome(samples[2]["genome"], size)]
    sheet = contact_sheet(frames, os.path.join(outdir, "crossover-strip.png"))
    report["sequences"]["crossover_twin_threeq_x_sample02"] = {
        "seed": 42, "child": phenogram("crossover-child", child,
                                        likeness="likeness disputed, not 100% (twin parent); abstract procedural"),
        "strip_sha256": sheet, "layout": "parent twin | child | parent sample"}

    with open(os.path.join(outdir, "phenograms.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("library", len(library), "phenograms; sequences:",
          {k: v.get("frames", 3) for k, v in report["sequences"].items()})
    return report

if __name__ == "__main__":
    demo()

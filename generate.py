#!/usr/bin/env python3
"""Frozen In Flames owned image stage v0.1.0.
Procedural SDF raymarching in pure numpy: zero assets, zero third-party
model weights. Text prompt keywords -> scene parameters -> image.
This is the owned generation pipeline that runs today; a learned image
model trains on this corpus + owned renders next (Azure, before Dec 22).
"""
import hashlib, json, math, os, sys
import numpy as np
from PIL import Image

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "samples")

def params_from_prompt(prompt: str) -> dict:
    h = int(hashlib.sha256(prompt.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(h)
    p = prompt.lower()
    return dict(
        seed=h,
        ice=1.0 if "ice" in p or "frozen" in p else 0.35,
        fire=1.0 if "fire" in p or "flame" in p else 0.35,
        twist=float(rng.uniform(1.5, 3.5)),
        hue_shift=float(rng.uniform(-0.15, 0.15)),
        cam_z=float(rng.uniform(3.2, 4.2)),
        glow=float(rng.uniform(0.6, 1.2)),
    )

def rot(p, a, axis):
    c, s = np.cos(a), np.sin(a)
    q = p.copy()
    if axis == 1:  # y
        q[...,0] = c*p[...,0] + s*p[...,2]; q[...,2] = -s*p[...,0] + c*p[...,2]
    else:          # x
        q[...,1] = c*p[...,1] - s*p[...,2]; q[...,2] = s*p[...,1] + c*p[...,2]
    return q

def sdf(p, par):
    p = rot(p, 0.85, 0)  # tilt so ring + core both read
    # twisted torus (flame ring) + displaced sphere (ice core), smooth-min union
    q = rot(p, par["twist"]*0.35, 1)
    ang = np.arctan2(q[...,2], q[...,0])
    q = rot(q, np.sin(ang*3.0)*0.18, 0)
    ring = np.stack([np.sqrt(q[...,0]**2+q[...,2]**2)-1.05, q[...,1]], -1)
    d_torus = np.sqrt((ring**2).sum(-1)) - 0.34
    disp = 0.10*np.sin(5*p[...,0])*np.sin(5*p[...,1])*np.sin(5*p[...,2])
    d_sphere = np.sqrt((p**2).sum(-1)) - 0.72 - disp
    k = 0.45
    h = np.clip(0.5 + 0.5*(d_torus-d_sphere)/k, 0, 1)
    d = (1-h)*d_torus + h*d_sphere - k*h*(1-h)
    return d, h  # h: 0=torus/fire, 1=sphere/ice

def render(prompt, size=512):
    par = params_from_prompt(prompt)
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float64)
    uv = np.stack([(xs/size-0.5)*2, (0.5-ys/size)*2], -1)
    ro = np.array([0.0, 0.35, par["cam_z"]])
    rd = np.concatenate([uv, -np.ones(uv.shape[:2])[...,None]*1.6], -1)
    rd /= np.linalg.norm(rd, axis=-1, keepdims=True)
    t = np.zeros(uv.shape[:2]); hit = np.zeros(uv.shape[:2], bool)
    glow_acc = np.zeros(uv.shape[:2])
    for _ in range(90):
        p = ro + rd*t[...,None]
        d, _h = sdf(p, par)
        glow_acc += np.exp(-np.abs(d)*6.0)*0.012
        step = np.maximum(d, 0.002)
        t = np.where(hit, t, t+step)
        hit |= (d < 0.0015) & (t < 12)
        if hit.all(): break
    p = ro + rd*t[...,None]
    eps = 0.002
    n = np.stack([sdf(p+np.array([eps,0,0]),par)[0]-sdf(p-np.array([eps,0,0]),par)[0],
                  sdf(p+np.array([0,eps,0]),par)[0]-sdf(p-np.array([0,eps,0]),par)[0],
                  sdf(p+np.array([0,0,eps]),par)[0]-sdf(p-np.array([0,0,eps]),par)[0]], -1)
    n /= (np.linalg.norm(n, axis=-1, keepdims=True)+1e-9)
    _, blend = sdf(p, par)
    light = np.array([0.6, 0.8, 0.7]); light /= np.linalg.norm(light)
    diff = np.clip((n*light).sum(-1), 0, 1)
    fres = np.power(1-np.clip(-(n*rd).sum(-1),0,1), 3)
    ice_col = np.array([0.45,0.75,1.0]) * par["ice"] + np.array([0.1,0.1,0.15])
    fire_col = np.array([1.0,0.42,0.08]) * par["fire"] + np.array([0.12,0.04,0.02])
    base = fire_col*(1-blend[...,None]) + ice_col*blend[...,None]
    col = base*(0.18+0.85*diff[...,None]) + fres[...,None]*np.array([0.5,0.7,1.0])*0.55
    bg = np.array([0.015,0.02,0.045]) + glow_acc[...,None]*np.array([0.9,0.45,0.15])*par["glow"]
    img = np.where(hit[...,None], col, bg)
    img = np.clip(img/(1+img)*1.9, 0, 1)  # Reinhard-ish tonemap
    return (img*255).astype(np.uint8), par

PROMPTS = [
    "frozen in flames ice core fire ring",
    "ice crystal heart wreathed in flame",
    "frozen sphere over fire torus dark void",
    "flames rising around frozen core emblem",
]

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for i, prompt in enumerate(PROMPTS):
        arr, par = render(prompt)
        name = f"sample-{i:02d}.png"
        path = os.path.join(OUT, name)
        Image.fromarray(arr).save(path)
        sha = hashlib.sha256(open(path,'rb').read()).hexdigest()
        rows.append(dict(file=name, prompt=prompt, params=par, sha256=sha,
                         generator="fif-image/generate.py SDF raymarch v0.1.0",
                         likeness="none - abstract procedural, no person depicted"))
        print(name, sha[:16], prompt)
    with open(os.path.join(OUT, "samples.json"), "w") as f:
        json.dump(rows, f, indent=2)

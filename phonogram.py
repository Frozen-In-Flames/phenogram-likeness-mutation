#!/usr/bin/env python3
"""Phonogram: sound-side genome for voice likeness mutation.

A phonogram is a normalized trait vector describing one voice state:
fundamental pitch, formant emphasis, timbre (harmonic rolloff, odd/even
balance, brightness), cadence (rate, vibrato), breath and resonance.
Operators mutate, recombine, and interpolate voice states deterministically,
exactly as phenogram.py does for visual states. Owner verdict is fitness.

Honest scope: synthesis today is an owned harmonic source-filter model
(no third-party weights, no third-party data). It renders voice-like tone
states for trait-space traversal and corpus generation. It is not speech,
not a clone, and voice likeness is disputed, not 100%. Reference states are
encoded from the owner's own recordings only; source audio is not included
in this repository and voice rights are reserved.
"""
import hashlib, json, math, os, wave
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SR = 22050

# trait: (min, max, default-normalized); genome values in [0,1]
TRAITS = {
    "pitch_hz":        (55.0, 330.0, 0.35),   # fundamental, log decoded
    "pitch_range":     (0.0, 12.0, 0.25),     # semitone excursion
    "formant1_hz":     (250.0, 1000.0, 0.35),
    "formant2_hz":     (600.0, 2800.0, 0.40),
    "formant_gain":    (0.0, 1.0, 0.5),
    "harmonic_rolloff":(0.2, 2.5, 0.45),      # spectral tilt exponent
    "odd_even":        (0.0, 1.0, 0.5),       # odd harmonic emphasis
    "brightness":      (0.0, 1.0, 0.5),       # high harmonic energy
    "breath":          (0.0, 1.0, 0.25),      # aspiration noise mix
    "resonance_q":     (1.0, 20.0, 0.4),      # formant sharpness
    "vibrato_rate_hz": (0.0, 8.0, 0.55),
    "vibrato_depth":   (0.0, 1.0, 0.3),       # semitones x2
    "cadence_hz":      (0.5, 6.0, 0.3),       # syllable-rate amplitude pulse
    "attack":          (0.01, 0.5, 0.2),      # envelope attack seconds
    "decay":           (0.05, 1.5, 0.4),      # envelope decay seconds
    "sub_weight":      (0.0, 1.0, 0.35),      # octave-below weight
}
NAMES = list(TRAITS)
LOG_TRAITS = {"pitch_hz", "formant1_hz", "formant2_hz", "resonance_q"}

def decode(genome):
    out = {}
    for n, g in zip(NAMES, genome):
        lo, hi, _ = TRAITS[n]
        if n in LOG_TRAITS:
            out[n] = math.exp(math.log(lo) + float(g) * (math.log(hi) - math.log(lo)))
        else:
            out[n] = lo + float(g) * (hi - lo)
    return out

def encode_params(params):
    g = []
    for n in NAMES:
        lo, hi, dflt = TRAITS[n]
        v = params.get(n, decode([dflt if x == n else 0 for x in NAMES])[n]
                       if False else None)
        if v is None:
            g.append(dflt); continue
        if n in LOG_TRAITS:
            g.append(min(1.0, max(0.0, (math.log(max(v, lo)) - math.log(lo)) /
                                  (math.log(hi) - math.log(lo)))))
        else:
            g.append(min(1.0, max(0.0, (v - lo) / (hi - lo))))
    return g

def phonogram(name, genome, source=None,
              likeness="voice likeness disputed, not 100%"):
    return {
        "schema": "fif-phonogram/1", "name": name, "traits": NAMES,
        "genome": [round(float(x), 6) for x in genome],
        "params": {k: round(v, 6) for k, v in decode(genome).items()},
        "source": source, "likeness": likeness,
        "genome_sha256": hashlib.sha256(
            json.dumps([round(float(x), 6) for x in genome]).encode()).hexdigest(),
    }

# operators: same deterministic family as phenogram.py
def mutate(genome, seed, rate=0.35, sigma=0.08):
    rng = np.random.default_rng(seed)
    g = np.array(genome, dtype=np.float64)
    mask = rng.random(len(g)) < rate
    return np.clip(g + mask * rng.normal(0, sigma, len(g)), 0, 1).tolist()

def crossover(a, b, seed, blend=0.5):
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

# ---- analysis: encode an owned recording as a phonogram ----
def _read_wav(path, max_seconds=20.0):
    w = wave.open(path)
    sr, ch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
    raw = w.readframes(min(n, int(sr * max_seconds)))
    dt = {1: np.uint8, 2: np.int16, 4: np.int32}[sw]
    x = np.frombuffer(raw, dtype=dt).astype(np.float64)
    if sw == 1: x = (x - 128) / 128.0
    else: x /= float(2 ** (8 * sw - 1))
    if ch > 1: x = x.reshape(-1, ch).mean(1)
    return x, sr

def analyze(path):
    """Estimate trait parameters from a recording. Coarse, labeled as such."""
    x, sr = _read_wav(path)
    # loudest 4 s window
    win = min(len(x), 4 * sr)
    if len(x) > win:
        hop = sr // 2
        starts = range(0, len(x) - win, hop)
        s = max(starts, key=lambda i: float(np.mean(x[i:i + win] ** 2)))
        x = x[s:s + win]
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    freqs = np.fft.rfftfreq(len(x), 1 / sr)
    # fundamental: strongest peak 55..330 Hz
    band = (freqs >= 55) & (freqs <= 330)
    f0 = float(freqs[band][np.argmax(spec[band])]) if band.any() else 110.0
    # formant proxies: strongest peaks in F1/F2 bands
    def peak(lo, hi, default):
        m = (freqs >= lo) & (freqs <= hi)
        return float(freqs[m][np.argmax(spec[m])]) if m.any() and spec[m].max() > 0 else default
    total = spec.sum() + 1e-12
    centroid = float((freqs * spec).sum() / total)
    hi_energy = float(spec[freqs > 4000].sum() / total)
    # harmonic rolloff: slope of log spectrum vs log freq, 200..4000 Hz
    m = (freqs >= 200) & (freqs <= 4000) & (spec > 0)
    slope = float(np.polyfit(np.log(freqs[m]), np.log(spec[m] + 1e-9), 1)[0]) if m.sum() > 10 else -1.0
    # odd/even harmonic balance around f0
    def harm(k):
        m = np.abs(freqs - k * f0) < f0 * 0.25
        return float(spec[m].max()) if m.any() else 0.0
    odd = harm(1) + harm(3) + harm(5); even = harm(2) + harm(4) + harm(6)
    # cadence: amplitude envelope modulation peak 0.5..6 Hz
    m256 = (len(x) // 256) * 256
    env = np.abs(x[:m256]).reshape(-1, 256).mean(1) if m256 else np.abs(x)
    env = env - env.mean()
    espec = np.abs(np.fft.rfft(env * np.hanning(len(env))))
    efreqs = np.fft.rfftfreq(len(env), 256 / sr)
    m = (efreqs >= 0.5) & (efreqs <= 6)
    cadence = float(efreqs[m][np.argmax(espec[m])]) if m.any() else 2.0
    params = {
        "pitch_hz": f0, "pitch_range": 3.0,
        "formant1_hz": peak(250, 1000, 500), "formant2_hz": peak(600, 2800, 1500),
        "formant_gain": 0.6, "harmonic_rolloff": min(2.5, max(0.2, -slope)),
        "odd_even": odd / (odd + even + 1e-12),
        "brightness": min(1.0, hi_energy * 4),
        "breath": min(1.0, hi_energy * 2), "resonance_q": 8.0,
        "vibrato_rate_hz": 5.0, "vibrato_depth": 0.25,
        "cadence_hz": cadence, "attack": 0.08, "decay": 0.6, "sub_weight": 0.3,
    }
    return params, {"spectral_centroid_hz": round(centroid, 1),
                    "analysis": "coarse spectral estimate, loudest 4 s window"}

# ---- synthesis: owned harmonic source-filter renderer ----
def render_genome(genome, seconds=2.0, seed=0):
    p = decode(genome)
    n = int(SR * seconds); t = np.arange(n) / SR
    vib = p["vibrato_depth"] * 2.0 * np.sin(2 * np.pi * p["vibrato_rate_hz"] * t)
    glide = p["pitch_range"] * 0.5 * np.sin(2 * np.pi * 0.25 * t)
    f0 = p["pitch_hz"] * 2 ** ((vib + glide) / 12.0)
    phase = 2 * np.pi * np.cumsum(f0) / SR
    y = np.zeros(n)
    for k in range(1, 40):
        fk = p["pitch_hz"] * k
        if fk > SR / 2: break
        amp = k ** (-p["harmonic_rolloff"])
        amp *= (p["odd_even"] if k % 2 else (1 - p["odd_even"])) * 2
        for f_c in (p["formant1_hz"], p["formant2_hz"]):
            amp *= 1 + p["formant_gain"] * p["resonance_q"] * 0.15 * \
                math.exp(-0.5 * ((math.log(fk / f_c)) * p["resonance_q"] / 4) ** 2)
        amp *= 1 + p["brightness"] * max(0.0, (fk - 2000) / 6000)
        y += amp * np.sin(k * phase)
    y += p["sub_weight"] * 0.8 * np.sin(phase / 2)
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 1, n)
    noise = np.convolve(noise, np.ones(32) / 32, "same")  # breathy lowpass
    y += p["breath"] * 0.6 * noise * (0.5 + 0.5 * np.sin(2 * np.pi * p["cadence_hz"] * t))
    pulse = 0.75 + 0.25 * np.sin(2 * np.pi * p["cadence_hz"] * t)
    env = np.minimum(1, t / max(p["attack"], 1e-3)) * \
        np.exp(-np.maximum(0, t - p["attack"]) / max(p["decay"], 1e-3))
    y = y * pulse * env
    y /= (np.max(np.abs(y)) + 1e-12)
    return (y * 0.9 * 32767).astype(np.int16)

def write_wav(path, samples):
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes(samples.tobytes())
    return hashlib.sha256(open(path, "rb").read()).hexdigest()

# Reference voice states from owner recordings (paths outside repo; hashes only)
REFERENCE_SOURCES = [
    ("humming-c-minor", "~/workspace/beatbox-to-midi-eval/aries-voice-pack/humming-c-minor.wav"),
    ("throat-singing-chromatic", "~/workspace/beatbox-to-midi-eval/aries-voice-pack/throat-singing-chromatic.wav"),
    ("aint-myself-lost-on-earth", "~/workspace/frozen-in-flames-kindling/reference-audio/ain't myself lost on earth.wav"),
]

def encode_references():
    out = []
    for name, path in REFERENCE_SOURCES:
        path = os.path.expanduser(path)
        if os.path.exists(path):
            params, meta = analyze(path)
            src = {"recording": os.path.basename(path),
                   "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest(),
                   **meta, "note": "owner recording, not included in repo, voice rights reserved"}
            out.append(phonogram(name, encode_params(params), source=src))
        else:
            out.append(phonogram(name, encode_params({}),
                                 source={"note": "reference recording not present on this machine; default genome"}))
    return out

def demo():
    outdir = os.path.join(HERE, "phonograms"); os.makedirs(outdir, exist_ok=True)
    refs = encode_references()
    report = {"schema": "fif-phonogram/1", "traits": NAMES,
              "library": refs, "sequences": {}}
    # morph humming -> throat singing, 5 steps concatenated with gaps
    a, b = refs[0]["genome"], refs[1]["genome"]
    hashes, frames = [], []
    for i, g in enumerate(interpolate(a, b, 5)):
        s = render_genome(g, seconds=1.6, seed=100 + i)
        hashes.append(write_wav(os.path.join(outdir, f"morph-{i:02d}.wav"), s))
        frames.append(s); frames.append(np.zeros(SR // 4, np.int16))
    strip = write_wav(os.path.join(outdir, "morph-strip.wav"), np.concatenate(frames))
    report["sequences"]["morph_humming_to_throat"] = {
        "from": refs[0]["name"], "to": refs[1]["name"], "steps": 5,
        "step_sha256": hashes, "strip_sha256": strip,
        "likeness": "voice likeness disputed, not 100%; harmonic tone states, not speech"}
    # mutation walk from reference song state
    g, hashes, frames = refs[2]["genome"], [], []
    for i in range(5):
        s = render_genome(g, seconds=1.6, seed=200 + i)
        hashes.append(write_wav(os.path.join(outdir, f"mutate-{i:02d}.wav"), s))
        frames.append(s); frames.append(np.zeros(SR // 4, np.int16))
        g = mutate(g, seed=20261219 + i)
    strip = write_wav(os.path.join(outdir, "mutate-strip.wav"), np.concatenate(frames))
    report["sequences"]["mutation_walk_reference"] = {
        "seed_base": 20261219, "rate": 0.35, "sigma": 0.08, "steps": 5,
        "step_sha256": hashes, "strip_sha256": strip}
    # crossover humming x throat, parents flanking child
    child = crossover(a, b, seed=42)
    frames = []
    for i, g in enumerate([a, child, b]):
        s = render_genome(g, seconds=1.6, seed=300 + i)
        frames.append(s); frames.append(np.zeros(SR // 4, np.int16))
    strip = write_wav(os.path.join(outdir, "crossover-strip.wav"), np.concatenate(frames))
    report["sequences"]["crossover_humming_x_throat"] = {
        "seed": 42, "child": phonogram("crossover-child", child),
        "strip_sha256": strip, "layout": "parent humming | child | parent throat"}
    with open(os.path.join(outdir, "phonograms.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("library", len(refs), "phonograms;",
          {r["name"]: round(r["params"]["pitch_hz"], 1) for r in refs})
    return report

if __name__ == "__main__":
    demo()

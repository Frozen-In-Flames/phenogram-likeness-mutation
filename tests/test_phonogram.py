import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import phonogram as ph

def base():
    return ph.encode_params({})

def test_bounds():
    g = base()
    for seed in range(20):
        assert all(0 <= x <= 1 for x in ph.mutate(g, seed))
        assert all(0 <= x <= 1 for x in ph.crossover(g, ph.mutate(g, seed), seed))

def test_interpolate_endpoints():
    a, b = base(), ph.mutate(base(), 7, rate=1.0, sigma=0.3)
    seq = ph.interpolate(a, b, 5)
    assert np.allclose(seq[0], a) and np.allclose(seq[-1], b)

def test_roundtrip():
    params = {"pitch_hz": 110.0, "formant1_hz": 500.0, "breath": 0.4}
    dec = ph.decode(ph.encode_params(params))
    assert abs(dec["pitch_hz"] - 110.0) < 1.0
    assert abs(dec["formant1_hz"] - 500.0) < 5.0
    assert abs(dec["breath"] - 0.4) < 0.01

def test_determinism_and_hash():
    g = base()
    assert ph.mutate(g, 42) == ph.mutate(g, 42)
    assert ph.phonogram("x", g)["genome_sha256"] == ph.phonogram("y", g)["genome_sha256"]
    s1 = ph.render_genome(g, seconds=0.5, seed=1)
    s2 = ph.render_genome(g, seconds=0.5, seed=1)
    assert np.array_equal(s1, s2) and np.max(np.abs(s1)) > 1000

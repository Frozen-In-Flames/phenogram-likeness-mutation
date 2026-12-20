import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from phenogram import (NAMES, crossover, decode, encode_params, interpolate,
                       mutate, phenogram)

BASE = encode_params(dict(ice=1.0, fire=0.8, yaw=0.3))

def test_genotype_dimension_and_bounds():
    assert len(BASE) == len(NAMES) == 16
    assert all(0.0 <= g <= 1.0 for g in BASE)

def test_encode_decode_round_trip():
    params = decode(BASE)
    again = encode_params(params)
    assert all(abs(a - b) < 1e-9 for a, b in zip(BASE, again))

def test_mutation_bounds_and_determinism():
    a = mutate(BASE, seed=7)
    b = mutate(BASE, seed=7)
    assert a == b
    assert all(0.0 <= g <= 1.0 for g in a)

def test_crossover_bounds_and_determinism():
    other = encode_params(dict(ice=0.2, fire=1.1, yaw=-0.9))
    a = crossover(BASE, other, seed=42)
    assert a == crossover(BASE, other, seed=42)
    assert all(0.0 <= g <= 1.0 for g in a)

def test_interpolation_endpoints_exact():
    other = encode_params(dict(ice=0.2, fire=1.1, yaw=-0.9))
    frames = interpolate(BASE, other, 7)
    assert len(frames) == 7
    assert all(abs(x - y) < 1e-12 for x, y in zip(frames[0], BASE))
    assert all(abs(x - y) < 1e-12 for x, y in zip(frames[-1], other))

def test_phenogram_hash_stable():
    r1 = phenogram("state", BASE)
    r2 = phenogram("state", BASE)
    assert r1["genome_sha256"] == r2["genome_sha256"]
    assert r1["schema"] == "fif-phenogram/1"

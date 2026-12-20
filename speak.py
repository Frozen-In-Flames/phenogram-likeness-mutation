#!/usr/bin/env python3
"""CLI: speak.py "any words" out.wav
User input -> dictionary phoneme arrays (rule fallback) -> Aries recorded
phoneme units -> pronunciation WAV. Prints the phoneme array per word."""
import sys, json
from phoneme_array import speak, write_wav

if __name__ == '__main__':
    if len(sys.argv) < 3:
        print('usage: speak.py "any words" out.wav'); sys.exit(2)
    audio, report = speak(sys.argv[1])
    write_wav(sys.argv[2], audio)
    print(json.dumps(report, indent=1))
    print('wrote', sys.argv[2])

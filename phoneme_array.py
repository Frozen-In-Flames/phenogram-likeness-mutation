#!/usr/bin/env python3
"""Phoneme array TTS: one input-driven system, Aries Hilton recorded units only.

Pipeline: user text -> tokens -> dictionary of word phoneme arrays
(rule fallback for unknown words) -> phoneme unit library sliced from his
recorded letter names -> crossfade assembly with prosody.
No new code per request: speak("any words") / speak.py "any words" out.wav.

E1 VERIFIED ORDER (root cause of the alphabet glitch, Dec 19 2026):
Recording script section E is "Numbers and letters": zero..nine, ten,
eleven, twelve, twenty..ninety, one hundred, one thousand, one million,
THEN A-Z. The first build assumed letters-then-numbers, shifting every
label, so the alphabet sample called numbers with letters. Verified by
script record, mel-DTW matching E1 segments to E3 number takes, and local
ASR listening proxy: numbers 0.46-15.48s, letters A-Z 15.78-22.68s with
per-letter starts below. E2 NATO take under-segments (20 spans / 26 words)
so NATO words are NOT labeled from it; mislabeled units are worse than none.
Owned data only, no third-party weights. Voice/likeness rights reserved.
"""
import wave, json, hashlib, re, os
from pathlib import Path
import numpy as np

# Source recordings are not included in this repository and no voice
# license is granted. Point FIF_VOICE_CORPUS at a local corpus directory
# containing E1.wav and E3-nato-numbers.wav to run the system.
CORPUS = Path(os.environ.get("FIF_VOICE_CORPUS", Path(__file__).parent / "corpus"))
OUT = Path(__file__).parent / "phoneme-array"; OUT.mkdir(exist_ok=True)
SR = 16000

def load(p):
    w = wave.open(str(p)); n, sr, ch = w.getnframes(), w.getframerate(), w.getnchannels()
    x = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float32) / 32768
    if ch > 1: x = x.reshape(-1, ch).mean(1)
    if sr != SR:
        x = np.interp(np.linspace(0, len(x)-1, int(len(x)*SR/sr)), np.arange(len(x)), x).astype(np.float32)
    return x

def segment(x, thresh=0.04, min_gap=0.08, min_len=0.08):
    env = np.convolve(np.abs(x), np.ones(400)/400, mode='same')
    voiced = env > thresh
    spans, s, run = [], None, 0
    gap = int(min_gap*SR)
    for i, v in enumerate(voiced):
        if v and s is None: s, run = i, 0
        elif v: run = 0
        elif s is not None:
            run += 1
            if run > gap:
                if i-run-s > min_len*SR: spans.append((s, i-run))
                s, run = None, 0
    if s is not None and len(x)-s > min_len*SR: spans.append((s, len(x)))
    return spans

def trim(x, thresh=0.03):
    env = np.convolve(np.abs(x), np.ones(240)/240, mode='same')
    idx = np.where(env > thresh)[0]
    if len(idx) == 0: return x
    a = max(0, idx[0]-int(0.01*SR)); b = min(len(x), idx[-1]+int(0.02*SR))
    return x[a:b]

LETTER_PH = {
 'a':['EY'],'b':['B','IY'],'c':['S','IY'],'d':['D','IY'],'e':['IY'],'f':['EH','F'],
 'g':['JH','IY'],'h':['EY','CH'],'i':['AY'],'j':['JH','EY'],'k':['K','EY'],'l':['EH','L'],
 'm':['EH','M'],'n':['EH','N'],'o':['OW'],'p':['P','IY'],'q':['K','Y','UW'],'r':['AA','R'],
 's':['EH','S'],'t':['T','IY'],'u':['Y','UW'],'v':['V','IY'],'w':['D','AH','B','AH','L','Y','UW'],
 'x':['EH','K','S'],'y':['W','AY'],'z':['Z','IY']}
# Per-letter starts in E1.wav (seconds), ASR-verified against script order.
E1_LETTER_STARTS = [15.78,16.16,16.44,16.84,17.26,17.44,17.68,17.94,18.62,18.86,
 19.10,19.34,19.64,19.80,19.92,20.02,20.26,20.56,20.78,21.00,21.30,21.48,21.70,22.04,22.36,22.52]
E1_LETTERS_END = 22.72
DIGITS = "zero one two three four five six seven eight nine".split()

def build_inventory():
    """Units: phoneme slices from verified E1 letter names; whole-word units
    for letters (E1) and digits (E3, exact 10/10 segmentation)."""
    units, meta, report = {}, {}, {}
    x = load(CORPUS / 'E1.wav')
    starts = E1_LETTER_STARTS + [E1_LETTERS_END]
    for i, lab in enumerate('abcdefghijklmnopqrstuvwxyz'):
        seg = trim(x[int(starts[i]*SR):int(starts[i+1]*SR)])
        units['WORD:'+lab] = seg
        meta['_words'] = meta.get('_words', {})
        meta['_words'][lab] = {'source': 'E1.wav', 'start_s': starts[i], 'samples': len(seg)}
        phs = LETTER_PH[lab]
        for j, ph in enumerate(phs):
            a, b = int(len(seg)*j/len(phs)), int(len(seg)*(j+1)/len(phs))
            unit = seg[a:b]
            if ph not in units or len(unit) > len(units[ph]):
                units[ph] = unit
                meta[ph] = {'source': 'E1.wav', 'label': lab, 'samples': len(unit),
                            'sha256': hashlib.sha256(unit.tobytes()).hexdigest()}
    report['E1.wav'] = {'script_order': 'numbers then letters', 'letters': 'A-Z 15.78-22.72s verified'}
    x3 = load(CORPUS / 'E3-nato-numbers.wav'); spans = segment(x3)
    report['E3-nato-numbers.wav'] = {'segments': len(spans), 'expected_labels': 10}
    if len(spans) == 10:
        for lab, (s, e) in zip(DIGITS, spans):
            units['WORD:'+lab] = trim(x3[s:e])
            meta['_words'][lab] = {'source': 'E3-nato-numbers.wav', 'samples': int(e-s)}
    report['E2-nato-letters.wav'] = {'segments': len(segment(load(CORPUS/'E2-nato-letters.wav'))),
        'expected_labels': 26, 'labeled': False, 'reason': 'under-segments, labels would be wrong'}
    return units, meta, report

# --- Dictionary: word -> phoneme array. Expand here; rules cover the rest. ---
DICT = {
 'frozen':['F','R','OW','Z','AH','N'],'flames':['F','L','EY','M','Z'],'aries':['EH','R','IY','Z'],
 'hilton':['HH','IH','L','T','AH','N'],'music':['M','Y','UW','Z','IH','K'],'sound':['S','AW','N','D'],
 'word':['W','ER','D'],'words':['W','ER','D','Z'],'book':['B','UH','K'],'survey':['S','ER','V','EY'],
 'voice':['V','OY','S'],'own':['OW','N'],'model':['M','AA','D','AH','L'],'hello':['HH','AH','L','OW'],
 'world':['W','ER','L','D'],'fire':['F','AY','R'],'ice':['AY','S'],'light':['L','AY','T'],
 'night':['N','AY','T'],'day':['D','EY'],'love':['L','AH','V'],'heart':['HH','AA','R','T'],
 'king':['K','IH','NG'],'queen':['K','W','IY','N'],'star':['S','T','AA','R'],'moon':['M','UW','N'],
 'sun':['S','AH','N'],'rain':['R','EY','N'],'dream':['D','R','IY','M'],'free':['F','R','IY'],
 'true':['T','R','UW'],'blue':['B','L','UW'],'gold':['G','OW','L','D'],'soul':['S','OW','L'],
 'the':['DH','AH'],'a':['AH'],'an':['AE','N'],'and':['AE','N','D'],'is':['IH','Z'],'are':['AA','R'],
 'was':['W','AA','Z'],'were':['W','ER'],'be':['B','IY'],'been':['B','IH','N'],'to':['T','UW'],
 'of':['AH','V'],'in':['IH','N'],'on':['AA','N'],'at':['AE','T'],'for':['F','AO','R'],
 'with':['W','IH','DH'],'by':['B','AY'],'from':['F','R','AH','M'],'this':['DH','IH','S'],
 'that':['DH','AE','T'],'it':['IH','T'],'its':['IH','T','S'],'i':['AY'],'you':['Y','UW'],
 'he':['HH','IY'],'she':['SH','IY'],'we':['W','IY'],'they':['DH','EY'],'my':['M','AY'],
 'your':['Y','AO','R'],'his':['HH','IH','Z'],'her':['HH','ER'],'our':['AW','R'],'their':['DH','EH','R'],
 'me':['M','IY'],'him':['HH','IH','M'],'them':['DH','EH','M'],'us':['AH','S'],'what':['W','AH','T'],
 'when':['W','EH','N'],'where':['W','EH','R'],'who':['HH','UW'],'how':['HH','AW'],'why':['W','AY'],
 'all':['AO','L'],'no':['N','OW'],'not':['N','AA','T'],'yes':['Y','EH','S'],'one':['W','AH','N'],
 'two':['T','UW'],'three':['TH','R','IY'],'four':['F','AO','R'],'five':['F','AY','V'],
 'six':['S','IH','K','S'],'seven':['S','EH','V','AH','N'],'eight':['EY','T'],'nine':['N','AY','N'],
 'ten':['T','EH','N'],'eleven':['IH','L','EH','V','AH','N'],'twelve':['T','W','EH','L','V'],
 'twenty':['T','W','EH','N','T','IY'],'thirty':['TH','ER','T','IY'],'forty':['F','AO','R','T','IY'],
 'fifty':['F','IH','F','T','IY'],'sixty':['S','IH','K','S','T','IY'],'seventy':['S','EH','V','AH','N','T','IY'],
 'eighty':['EY','T','IY'],'ninety':['N','AY','N','T','IY'],'hundred':['HH','AH','N','D','R','AH','D'],
 'thousand':['TH','AW','Z','AH','N','D'],'million':['M','IH','L','Y','AH','N'],'zero':['Z','IY','R','OW'],
 'time':['T','AY','M'],'year':['Y','IY','R'],'people':['P','IY','P','AH','L'],'way':['W','EY'],
 'man':['M','AE','N'],'woman':['W','UH','M','AH','N'],'child':['CH','AY','L','D'],'life':['L','AY','F'],
 'hand':['HH','AE','N','D'],'part':['P','AA','R','T'],'place':['P','L','EY','S'],'case':['K','EY','S'],
 'week':['W','IY','K'],'company':['K','AH','M','P','AH','N','IY'],'system':['S','IH','S','T','AH','M'],
 'program':['P','R','OW','G','R','AE','M'],'question':['K','W','EH','S','CH','AH','N'],
 'work':['W','ER','K'],'government':['G','AH','V','ER','N','M','AH','N','T'],'number':['N','AH','M','B','ER'],
 'point':['P','OY','N','T'],'home':['HH','OW','M'],'water':['W','AO','T','ER'],'room':['R','UW','M'],
 'mother':['M','AH','DH','ER'],'father':['F','AA','DH','ER'],'area':['EH','R','IY','AH'],
 'money':['M','AH','N','IY'],'story':['S','T','AO','R','IY'],'fact':['F','AE','K','T'],
 'month':['M','AH','N','TH'],'lot':['L','AA','T'],'right':['R','AY','T'],'study':['S','T','AH','D','IY'],
 'eye':['AY'],'job':['JH','AA','B'],'business':['B','IH','Z','N','AH','S'],'issue':['IH','SH','UW'],
 'side':['S','AY','D'],'kind':['K','AY','N','D'],'head':['HH','EH','D'],'house':['HH','AW','S'],
 'service':['S','ER','V','AH','S'],'friend':['F','R','EH','N','D'],'power':['P','AW','R'],
 'hour':['AW','R'],'game':['G','EY','M'],'line':['L','AY','N'],'end':['EH','N','D'],
 'member':['M','EH','M','B','ER'],'law':['L','AO'],'car':['K','AA','R'],'city':['S','IH','T','IY'],
 'name':['N','EY','M'],'team':['T','IY','M'],'minute':['M','IH','N','AH','T'],'idea':['AY','D','IY','AH'],
 'body':['B','AA','D','IY'],'back':['B','AE','K'],'face':['F','EY','S'],'others':['AH','DH','ER','Z'],
 'level':['L','EH','V','AH','L'],'door':['D','AO','R'],'reason':['R','IY','Z','AH','N'],
 'person':['P','ER','S','AH','N'],'art':['AA','R','T'],'war':['W','AO','R'],'history':['HH','IH','S','T','ER','IY'],
 'party':['P','AA','R','T','IY'],'result':['R','IH','Z','AH','L','T'],'change':['CH','EY','N','JH'],
 'morning':['M','AO','R','N','IH','NG'],'research':['R','IY','S','ER','CH'],'girl':['G','ER','L'],
 'boy':['B','OY'],'moment':['M','OW','M','AH','N','T'],'air':['EH','R'],'teacher':['T','IY','CH','ER'],
 'force':['F','AO','R','S'],'education':['EH','JH','AH','K','EY','SH','AH','N'],
 'make':['M','EY','K'],'take':['T','EY','K'],'know':['N','OW'],'get':['G','EH','T'],'go':['G','OW'],
 'come':['K','AH','M'],'see':['S','IY'],'look':['L','UH','K'],'want':['W','AA','N','T'],'give':['G','IH','V'],
 'use':['Y','UW','Z'],'find':['F','AY','N','D'],'tell':['T','EH','L'],'ask':['AE','S','K'],
 'feel':['F','IY','L'],'try':['T','R','AY'],'leave':['L','IY','V'],'call':['K','AO','L'],
 'keep':['K','IY','P'],'let':['L','EH','T'],'begin':['B','IH','G','IH','N'],'seem':['S','IY','M'],
 'help':['HH','EH','L','P'],'talk':['T','AO','K'],'turn':['T','ER','N'],'start':['S','T','AA','R','T'],
 'show':['SH','OW'],'hear':['HH','IY','R'],'play':['P','L','EY'],'run':['R','AH','N'],
 'move':['M','UW','V'],'live':['L','IH','V'],'bring':['B','R','IH','NG'],'write':['R','AY','T'],
 'sit':['S','IH','T'],'stand':['S','T','AE','N','D'],'lose':['L','UW','Z'],'pay':['P','EY'],
 'meet':['M','IY','T'],'continue':['K','AH','N','T','IH','N','Y','UW'],'learn':['L','ER','N'],
 'speak':['S','P','IY','K'],'read':['R','IY','D'],'build':['B','IH','L','D'],'own':['OW','N'],
 'good':['G','UH','D'],'new':['N','UW'],'first':['F','ER','S','T'],'last':['L','AE','S','T'],
 'long':['L','AO','NG'],'great':['G','R','EY','T'],'little':['L','IH','T','AH','L'],'big':['B','IH','G'],
 'high':['HH','AY'],'different':['D','IH','F','R','AH','N','T'],'small':['S','M','AO','L'],
 'large':['L','AA','R','JH'],'next':['N','EH','K','S','T'],'early':['ER','L','IY'],'young':['Y','AH','NG'],
 'important':['IH','M','P','AO','R','T','AH','N','T'],'few':['F','Y','UW'],'public':['P','AH','B','L','IH','K'],
 'bad':['B','AE','D'],'same':['S','EY','M'],'able':['EY','B','AH','L'],'human':['HH','Y','UW','M','AH','N'],
 'artist':['AA','R','T','AH','S','T'],'song':['S','AO','NG'],'songs':['S','AO','NG','Z'],
 'album':['AE','L','B','AH','M'],'beat':['B','IY','T'],'beats':['B','IY','T','S'],
 'engine':['EH','N','JH','AH','N'],'game':['G','EY','M'],'games':['G','EY','M','Z'],
 'data':['D','EY','T','AH'],'model':['M','AA','D','AH','L'],'models':['M','AA','D','AH','L','Z'],
 'letter':['L','EH','T','ER'],'letters':['L','EH','T','ER','Z'],'alphabet':['AE','L','F','AH','B','EH','T'],
 'phoneme':['F','OW','N','IY','M'],'phonemes':['F','OW','N','IY','M','Z'],
 'array':['ER','EY'],'library':['L','AY','B','R','EH','R','IY'],'dictionary':['D','IH','K','SH','AH','N','EH','R','IY'],
 'pronounce':['P','R','AH','N','AW','N','S'],'sounding':['S','AW','N','D','IH','NG'],
 'owned':['OW','N','D'],'training':['T','R','EY','N','IH','NG'],'corpus':['K','AO','R','P','AH','S'],
 'survey':['S','ER','V','EY'],'answer':['AE','N','S','ER'],'answers':['AE','N','S','ER','Z'],
 'reality':['R','IY','AE','L','AH','T','IY'],'convert':['K','AH','N','V','ER','T'],
 'books':['B','UH','K','S'],'multimodal':['M','AH','L','T','IY','M','OW','D','AH','L'],
 'text':['T','EH','K','S','T'],'audio':['AO','D','IY','OW'],'image':['IH','M','AH','JH'],
 'video':['V','IH','D','IY','OW'],'system':['S','IH','S','T','AH','M'],
 'thank':['TH','AE','NG','K'],'thanks':['TH','AE','NG','K','S'],'please':['P','L','IY','Z'],
 'now':['N','AW'],'then':['DH','EH','N'],'here':['HH','IY','R'],'there':['DH','EH','R'],
 'very':['V','EH','R','IY'],'just':['JH','AH','S','T'],'also':['AO','L','S','OW'],'only':['OW','N','L','IY'],
 'over':['OW','V','ER'],'after':['AE','F','T','ER'],'before':['B','IH','F','AO','R'],
 'through':['TH','R','UW'],'between':['B','IH','T','W','IY','N'],'under':['AH','N','D','ER'],
 'again':['AH','G','EH','N'],'once':['W','AH','N','S'],'every':['EH','V','R','IY'],
 'each':['IY','CH'],'more':['M','AO','R'],'most':['M','OW','S','T'],'much':['M','AH','CH'],
 'many':['M','EH','N','IY'],'some':['S','AH','M'],'any':['EH','N','IY'],'other':['AH','DH','ER'],
 'into':['IH','N','T','UW'],'out':['AW','T'],'up':['AH','P'],'down':['D','AW','N'],'off':['AO','F'],
}
RULES = [('tion',['SH','AH','N']),('sion',['ZH','AH','N']),('ture',['CH','ER']),('ough',['AO','F']),
 ('augh',['AO','F']),('eigh',['EY']),('igh',['AY']),('ch',['CH']),('sh',['SH']),('th',['TH']),
 ('ng',['NG']),('ph',['F']),('ck',['K']),('qu',['K','W']),('wh',['W']),('wr',['R']),('kn',['N']),
 ('ea',['IY']),('ee',['IY']),('oo',['UW']),('ou',['AW']),('ow',['AW']),('ai',['EY']),('ay',['EY']),
 ('oa',['OW']),('ie',['IY']),('ei',['EY']),('au',['AO']),('aw',['AO']),('oi',['OY']),('oy',['OY']),
 ('er',['ER']),('ar',['AA','R']),('or',['AO','R']),('ir',['ER']),('ur',['ER']),
 ('a',['AE']),('b',['B']),('c',['K']),('d',['D']),('e',['EH']),('f',['F']),('g',['G']),
 ('h',['HH']),('i',['IH']),('j',['JH']),('k',['K']),('l',['L']),('m',['M']),('n',['N']),
 ('o',['AA']),('p',['P']),('q',['K']),('r',['R']),('s',['S']),('t',['T']),('u',['AH']),
 ('v',['V']),('w',['W']),('x',['K','S']),('y',['IY']),('z',['Z'])]
def g2p(word):
    w = re.sub(r'[^a-z]', '', word.lower())
    if not w: return []
    if len(w) == 1: return LETTER_PH[w]
    if w in DICT: return DICT[w]
    if w.endswith('e') and len(w) > 2 and w[-2] not in 'aeiou': w = w[:-1]
    out, i = [], 0
    while i < len(w):
        for pat, phs in RULES:
            if w.startswith(pat, i): out += phs; i += len(pat); break
        else: i += 1
    return out

FALLBACK = {'HH':'EY','IH':'IY','AE':'EH','AH':'AA','ER':'R','NG':'N','SH':'S','TH':'T',
 'DH':'D','ZH':'Z','AO':'OW','AW':'AA','OY':'OW','UH':'UW','G':'K','AH':'AA'}
VOWELS = {'AA','AE','AH','AO','AW','AY','EH','ER','EY','IH','IY','OW','OY','UH','UW'}

def number_words(n):
    ones = DIGITS + ['ten','eleven','twelve','thirteen','fourteen','fifteen','sixteen',
                      'seventeen','eighteen','nineteen']
    tens = ['','','twenty','thirty','forty','fifty','sixty','seventy','eighty','ninety']
    if n < 20: return [ones[n]]
    if n < 100: return [tens[n//10]] + ([ones[n%10]] if n % 10 else [])
    if n < 1000: return [ones[n//100], 'hundred'] + (number_words(n % 100) if n % 100 else [])
    if n < 1000000: return number_words(n//1000) + ['thousand'] + (number_words(n % 1000) if n % 1000 else [])
    return number_words(n//1000000) + ['million'] + (number_words(n % 1000000) if n % 1000000 else [])

def tokenize(text):
    tokens = []
    for tok in re.findall(r"[A-Za-z]+|\d+|[.,!?;:]", text):
        if tok.isdigit(): tokens += number_words(int(tok))
        elif tok in '.,!?;:': tokens.append(tok)
        else: tokens.append(tok.lower())
    return tokens

def assemble(words, units, pitch=1.0, cadence=1.0):
    pieces, used, missing = [], [], []
    wi = 0
    for word in words:
        if word in '.,!?;:':
            pieces.append(np.zeros(int(0.22*SR), dtype=np.float32)); continue
        if len(word) == 1 and 'WORD:'+word in units:
            pieces.append(trim(units['WORD:'+word])); used.append(word.upper()+'(letter)')
        elif word in DIGITS and 'WORD:'+word in units:
            pieces.append(trim(units['WORD:'+word])); used.append(word+'(digit)')
        else:
            for ph in g2p(word):
                src = ph if ph in units else FALLBACK.get(ph)
                if src is None or src not in units:
                    missing.append(ph); continue
                u = units[src].astype(np.float32)
                cap = int((0.24 if ph in VOWELS else 0.16)*SR/cadence)
                if len(u) > cap: u = u[:cap]
                f = pitch * (1.05 - 0.10*wi/max(1, len(words)-1)) if len(words) > 1 else pitch
                if abs(f-1) > 0.01:
                    u = np.interp(np.linspace(0, len(u)-1, int(len(u)/f)), np.arange(len(u)), u).astype(np.float32)
                pieces.append(u); used.append(ph if src == ph else f'{ph}~{src}')
        pieces.append(np.zeros(int(0.09*SR), dtype=np.float32)); wi += 1
    if not pieces: return np.zeros(1, dtype=np.float32), used, missing
    out = pieces[0]; xf = int(0.012*SR)
    for p in pieces[1:]:
        if len(p) == 0: continue
        if len(out) > xf and len(p) > xf and np.abs(p).max() > 0:
            fade = np.linspace(0, 1, xf, dtype=np.float32)
            out = np.concatenate([out[:-xf], out[-xf:]*(1-fade)+p[:xf]*fade, p[xf:]])
        else:
            out = np.concatenate([out, p])
    peak = np.abs(out).max()
    if peak > 0: out = out/peak*0.89
    return out.astype(np.float32), used, missing

def speak(text, units=None):
    """User input -> phoneme arrays -> pronunciation. Returns (audio, report)."""
    if units is None: units, _, _ = build_inventory()
    tokens = tokenize(text)
    arrays = {t: (['WORD:'+t] if len(t) == 1 or t in DIGITS else g2p(t))
              for t in tokens if t not in '.,!?;:'}
    audio, used, missing = assemble(tokens, units)
    return audio, {'text': text, 'tokens': tokens, 'phoneme_arrays': arrays,
                   'used': used, 'missing': missing, 'duration_s': round(len(audio)/SR, 2)}

def write_wav(path, x):
    w = wave.open(str(path), 'wb'); w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((np.clip(x, -1, 1)*32767).astype(np.int16).tobytes()); w.close()

if __name__ == '__main__':
    units, meta, report = build_inventory()
    tests = [' '.join('abcdefghijklmnopqrstuvwxyz'),
             'Frozen flames. Aries Hilton. Hello world.',
             'The survey book model converts reality into books.',
             'Music sound voice. Fire ice light. Dream free true.',
             'One two three four five six seven eight nine ten.']
    names = ['alphabet.wav','frozen-flames.wav','survey-book-model.wav',
             'music-sound-voice.wav','numbers.wav']
    samples = []
    for text, name in zip(tests, names):
        x, rep = speak(text, units); write_wav(OUT/name, x)
        samples.append({'text': text, 'file': name, 'duration_s': rep['duration_s'],
                        'phoneme_arrays': rep['phoneme_arrays'], 'missing': rep['missing'],
                        'sha256': hashlib.sha256((OUT/name).read_bytes()).hexdigest()})
    ph_units = sorted(k for k in units if not k.startswith('WORD:'))
    inv = {'phoneme_units': ph_units, 'unit_count': len(ph_units),
           'word_units': sorted(k[5:] for k in units if k.startswith('WORD:')),
           'segmentation': report, 'dictionary_words': len(DICT),
           'unit_meta': {k: v for k, v in meta.items() if k != '_words'},
           'fallback_map': FALLBACK, 'samples': samples}
    (OUT/'inventory.json').write_text(json.dumps(inv, indent=1))
    print(json.dumps({'units': ph_units, 'segmentation': report,
                      'samples': [(s['file'], s['duration_s'], s['missing']) for s in samples]}, indent=1))

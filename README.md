# Phenogram Likeness Mutation

A method for representing a likeness state as a point in a continuous
latent trait space, and for traversing that space by mutation,
recombination, and interpolation under owner-verdict selection pressure.

Author: Aries Drake Hilton (Frozen In Flames). December 19, 2026.

## Name sheet

| Term as stated | Implemented mechanism | Shipped name |
|---|---|---|
| Phenogram | Normalized trait vector in [0,1]^16 with provenance and content hash | `phenogram` record, schema `fif-phenogram/1` |
| Mutate between my likeness | Gaussian trait perturbation, uniform crossover with partial blend, smoothstep interpolation between state vectors | `mutate`, `crossover`, `interpolate` |
| Likeness state | View, framing, and environment proxy traits of a reference render, plus scene traits of the procedural renderer | Twin-state phenograms, sample phenograms |
| Selection | Owner verdict as fitness function over generated variants | Selection protocol, Section 4 |
| Phonogram | Normalized voice trait vector in [0,1]^16: pitch, formants, timbre, cadence, breath, resonance | `phonogram` record, schema `fif-phonogram/1`, Section 9 |
| Phoneme array | Input-driven concatenative synthesis: user words, dictionary phoneme arrays, recorded unit library, crossfade assembly | `speak.py`, `phoneme_array.py`, Section 10 |

## Abstract

Discrete renders are isolated points: no path exists between two likeness
states, and no variant can be generated except by manual reconstruction.
This method encodes each state as a phenogram, a genotype vector over a
defined phenotype trait set, so that likeness becomes a continuous latent
trait space. Mutation explores neighborhoods of a state, recombination
mixes traits of two parent states, and interpolation traverses the segment
between states. Rendered variants are scored by the owner verdict, which
acts as selection pressure: traits that approach the reference likeness
persist, traits that diverge are bred out. The same operators multiply a
small reference set into a labeled synthetic corpus for training an
owned-architecture image model, with no third-party data and no third-party
model weights.

## 1. Claims

1. A likeness state can be represented as a normalized genotype vector
   over an explicit phenotype trait set, with provenance (source asset,
   content hash, likeness label) carried in the record.
2. Mutation, recombination, and interpolation over that vector generate
   valid intermediate and neighboring states deterministically from a seed.
3. Owner-verdict selection over generated variants defines a fitness
   landscape whose optimum is the reference likeness, making likeness
   searchable rather than manually reconstructed.
4. Operator-generated variants constitute a labeled synthetic training
   corpus (image, phenogram) suitable for an owned-architecture image
   model trained from random initialization.

Claims 1 and 2 are implemented and measured in this repository. Claim 3
is implemented as protocol; fitness measurements accumulate with owner
verdicts and are not yet reported. Claim 4 is a stated implication;
training on the generated corpus is future work and is labeled unproven.

## 2. Implications

- Continuous trait space: every point on an interpolation path is a valid
  state, so morph sequences between likeness states are generated, not
  keyframed.
- Corpus multiplication: a small owned reference set yields thousands of
  labeled variants, addressing the data scarcity that blocks owned image
  model training.
- Evolutionary refinement: selection pressure from the owner verdict
  converts subjective likeness judgment into a measurable optimization
  signal, generation over generation.
- Provenance: each variant carries its parentage, seed, and genome hash,
  so any generated image is reproducible and auditable.

## 3. Methods

### 3.1 Phenotype trait set

Sixteen traits, each with a defined physical range, normalized to [0,1]
in the genotype: ice and fire balance, twist, hue shift, camera distance,
glow, core radius, ring radius, ring tube, displacement, tilt, yaw,
fresnel strength, light angle, smooth-union radius, and void depth.
Decoding maps genotype to renderer parameters by affine rescaling per
trait. Encoding inverts the map with clamping.

### 3.2 Genotype operators

- Mutation: each trait is perturbed with probability 0.35 by Gaussian
  noise of standard deviation 0.08 in normalized units, then clamped to
  [0,1]. Small sigma keeps offspring in the parent neighborhood.
- Recombination: uniform crossover selects each trait from either parent
  with equal probability, followed by a partial blend toward the other
  parent, preserving parental trait values while softening discontinuities.
- Interpolation: linear interpolation in genotype space with smoothstep
  easing, producing morph sequences whose endpoints are the parent states
  exactly.

All operators are deterministic given an integer seed.

### 3.3 Renderer

The phenotype is rendered by an owned procedural signed-distance-field
raymarcher: a twisted torus smooth-min union with a displaced spherical
core, fresnel term, glow accumulation, and tonemapping. Zero asset files,
zero third-party model weights. The renderer is the measurement instrument
for the trait space, not a likeness claim: output today is abstract
emblem form, not photoreal depiction.

### 3.4 Reference states

Reference renders of the owner digital twin (head front, head
three-quarter, head profile, full front) are encoded as phenograms over
view, framing, and environment proxy traits. This encoding deliberately
excludes facial geometry. Twin likeness is disputed and is not 100%; the
acceptance bar remains 100% owner-verified likeness.

## 4. Selection protocol

1. Generate a population of variants by mutation and recombination from
   the current best phenogram.
2. The owner scores variants against the reference likeness. The verdict
   is the fitness function; no proxy metric substitutes for it.
3. Survivors recombine; the population mean moves toward the reference.
4. Repeat. Fitness, parentage, and seeds are recorded per generation.

## 5. Proofs

Reproduce with `python3 phenogram.py`. The demonstration generates:

- A seven-frame morph sequence interpolating between two twin-state
  phenograms (head front to full front), with contact strip.
- A five-frame mutation walk from a sample phenogram under a fixed seed
  chain.
- A recombination strip: parent, child, parent.

Each frame is content-hashed (SHA-256) in `phenograms/phenograms.json`
with its genome, seed, and likeness label. Operator correctness is
verified by the test suite in `tests/`: genotype bounds under mutation
and recombination, interpolation endpoint exactness, encode-decode
round-trip, determinism under seed, and genome hash stability.

Sample morph strip: `proof/morph-twin-strip.png`.

## 6. Novelty

The components of this method are established, and no claim is made on
them individually: latent-space interpolation is standard in generative
modeling; mutation and recombination are the operators of genetic
algorithms; the genotype and phenotype distinction is classical genetics
and evolutionary computation. The novelty is in the composition, which is
non-obvious in four specific respects.

1. Renderer-independent likeness genome. The phenogram encodes likeness
   state once and renders through interchangeable instruments: the
   procedural signed-distance-field renderer in this repository, and the
   reference twin renders from which twin-state phenograms are encoded.
   The genome is the likeness; the renderer is replaceable. Prior latent
   methods bind the latent vector to one trained decoder. Here the vector
   survives renderer substitution, so likeness accumulated under one
   instrument transfers to the next.
2. Owner verdict as fitness function. The subject of the likeness is the
   ground truth and the selection authority. Fitness is not a proxy
   metric, a discriminator score, or a third-party rating; it is the
   owner's judgment of resemblance to himself, recorded per generation.
   Selection pressure therefore optimizes the actual objective, exact
   likeness, rather than a correlate of it.
3. Corpus multiplication under an ownership constraint. Operator-generated
   variants multiply a small owned reference set into a labeled synthetic
   corpus with zero third-party data and zero third-party model weights.
   The constraint is the point: the corpus exists because the operators
   generate it, so an owned-architecture image model can be trained
   without surrendering the likeness to an external dataset or base model.
4. Continuity with survey-to-book. The same structure governs the
   author's survey-to-book method: survey answers form a trait vector,
   and the generated book is its phenotype. Phenogram likeness mutation
   applies that architecture to visual identity: state vector in,
   rendered phenotype out, owner verdict as selection. One method, two
   media.

In summary: incremental components, novel composition. The measurable
consequence is selection toward a defined acceptance bar, 100%
owner-verified likeness, with fitness, parentage, and seeds recorded so
progress is auditable rather than asserted.

## 9. Phonogram: the sound-side genome

The phenogram encodes a visual likeness state. The phonogram encodes a
voice state by the same architecture, so identity becomes traversable in
both media under one operator family and one selection authority.

### 9.1 Voice phenotype trait set

Sixteen traits, normalized to [0,1], decoded with logarithmic scaling
where perception is logarithmic: fundamental pitch and pitch range;
first and second formant frequencies, formant gain, and resonance
sharpness (Q); harmonic rolloff (spectral tilt), odd/even harmonic
balance, and brightness; breath (aspiration noise); vibrato rate and
depth; cadence (syllable-rate amplitude pulse); attack and decay; and
sub-octave weight. The trait set separates source (pitch, vibrato),
filter (formants, resonance), timbre (rolloff, odd/even, brightness,
breath), and prosody (cadence, envelope), following classical
source-filter voice production theory.

### 9.2 Encoding, operators, synthesis

Reference voice states are encoded from the author's own recordings only
(humming, throat singing, and a reference song performance) by coarse
spectral analysis of the loudest window: fundamental and formant peaks,
spectral tilt, odd/even harmonic balance, high-frequency energy, and
envelope modulation rate. Source recordings are not included in this
repository; records carry content hashes and provenance only.

Mutation, recombination, and interpolation are the identical deterministic
operators of Section 3.2, applied to the voice genome. Synthesis is an
owned harmonic source-filter renderer: harmonic series shaped by rolloff
and formant emphasis, sub-octave, breath noise, vibrato and cadence
modulation, and amplitude envelope. Zero third-party data, zero
third-party model weights.

### 9.3 Proofs and honest scope

Reproduce with `python3 phonogram.py`. The demonstration generates a
five-step morph between humming and throat-singing states, a five-step
mutation walk from the reference song state, and a recombination strip
with parents flanking the child, as WAV files in `phonograms/`, each
content-hashed in `phonograms/phonograms.json`. Operator tests are in
`tests/test_phonogram.py`.

Scope is stated plainly. Synthesis today renders voice-like harmonic tone
states for trait-space traversal and labeled corpus generation. It is not
speech, not a voice clone, and voice likeness is disputed, not 100%. The
acceptance bar is the same as the visual side: 100% owner-verified
likeness under owner-verdict selection, fitness recorded per generation.
When a learned owned-architecture voice model lands, the same genome
conditions it and morphs become voice morphs without changing the
operator layer. That continuity, one genome architecture across image
and voice, is the composition this extension adds: renderer-independent
identity state, owner verdict as fitness, corpus multiplication under an
ownership constraint, in sound as in image.

## 10. Phoneme array: articulation from recorded units

The phonogram traverses voice trait space. The phoneme array articulates:
it sounds out arbitrary user words using only the author's recorded
phoneme units, with no third-party model weights and no fine-tune of
another party's voice model. One input-driven system serves every
request; no new code is written per utterance.

### 10.1 Architecture

Pipeline: user text is tokenized; each word is resolved through a
dictionary of word phoneme arrays (250+ entries) with a rule-based
grapheme-to-phoneme fallback for unknown words; digits expand to number
words and single letters call the recorded letter unit directly; the
resulting phoneme array per word is assembled from a unit library sliced
from the author's recorded letter names, with 12 ms crossfades, duration
caps, word gaps, and pitch-contour and cadence prosody informed by the
phonogram traits of Section 9. The command line form is
`python3 speak.py "any words" out.wav`, which prints the phoneme array
for every word before writing the WAV, so the pronunciation plan is
inspectable rather than opaque.

Source recordings are not included in this repository. The code reads a
local corpus directory named by the `FIF_VOICE_CORPUS` environment
variable. Unit inventory, per-unit content hashes, and provenance are
recorded in `phoneme-array/inventory.json`: 25 phoneme units and 36 word
units. One gap is reported rather than concealed: the phoneme HH has no
recorded unit and routes through a labeled fallback map, as do ten other
phonemes without direct units.

### 10.2 Alphabet proof and root-cause record

`phoneme-array/alphabet.wav` is the proof artifact: the recorded letter
units called in sequence, A through Z, verified by transcription proxy
with no numbers present. SHA-256
`cbe3b2cf2089822d8d4477c22781c03267186f04bf0abfd1682491e14a25afda`.
`phoneme-array/numbers.wav` and `phoneme-array/test-sentence.wav` are
companion proofs through the same system.

The proof exists because the first build failed instructively. The
recording script section E is "Numbers and letters": zero through nine,
ten, eleven, twelve, twenty through ninety, one hundred, one thousand,
one million, then A through Z. The first build assumed the reverse order
and labeled 36 silence segments accordingly, shifting every label, so
the alphabet sample called numbers with letters. Root cause was verified
three ways: the script record, mel-DTW matching of segments to the
separate number takes, and a local transcription proxy placing numbers
at 0.46 to 15.48 seconds and letters A through Z at 15.78 to 22.72
seconds. The NATO take under-segments (20 spans for 26 words) and is not
labeled, on the principle that mislabeled units are worse than none. The
regenerated alphabet is the corrected artifact.

### 10.3 Augmentation measurement

Pitch, time, and gain augmentation of the author's corpus was measured
on the companion owned audio model, same architecture and initialization,
held-out files never augmented. Pitch shifts of plus and minus one to
three semitones with formant preservation, time stretch, and gain
variants multiplied training context from 253.0 seconds to 3,257.7
seconds. Held-out next-frame mean squared error improved from 0.1167 to
0.1048, against 0.1198 for an unaugmented control at equal steps, so
augmentation itself, not additional steps, drove the gain. Augmentation
multiplies context; it does not create phoneme coverage. The phoneme
array supplies articulation from recorded coverage; augmentation supplies
robustness. Neither substitutes for the other.

### 10.4 Honest scope

Articulation today is sounded-out, not fluent text-to-speech.
Proportional slicing of letter names is coarse alignment, not forced
alignment; concatenation artifacts are expected; sentence intelligibility
is weak and two attempted improvements measured worse and were reverted.
The next step is forced alignment against the recorded phoneme word list
and sentences for diphone units. What is proven is narrower and exact:
arbitrary input words resolve to inspectable phoneme arrays and are
pronounced from the author's recorded units alone, alphabet first.

## 7. Limitations

- Rendering is procedural and abstract. No photoreal likeness is claimed
  or produced by this method in its current form.
- Twin-state encoding uses proxy traits, not facial geometry. Likeness of
  the reference twin is disputed, not 100%.
- No learned image model is included. Corpus generation for owned-model
  training is implemented; training itself is future work.
- Fitness measurements under the selection protocol are not yet reported.
- Phonogram synthesis is harmonic tone, not speech or voice cloning. Voice
  likeness is disputed, not 100%. Reference encoding is coarse spectral
  estimation, labeled as such in each record.
- Phoneme array articulation is sounded-out concatenation, not fluent
  text-to-speech. Alignment is coarse, the HH unit is missing and routes
  through a labeled fallback, and sentence intelligibility is weak.

## 8. Reproducibility

Dependencies: Python 3, NumPy, Pillow. `python3 phenogram.py` regenerates
all visual sequences deterministically; `python3 phonogram.py` regenerates
all voice sequences. `python3 -m pytest tests/` runs the operator test
suites for both genomes.

## License

Licensing is split deliberately, best instrument per asset class rather
than one license applied to everything.

- Code (`phenogram.py`, `phonogram.py`, `phoneme_array.py`, `speak.py`,
  `generate.py`, `tests/`): Apache License 2.0,
  see `LICENSE`. Chosen for its express patent grant and retaliation
  clause: implementers receive patent rights in the method as implemented,
  and lose them if they assert patents against it. Adoption with patent
  peace is the correct posture for a published method.
- Method text and figures (this README, `proof/` strips): Creative
  Commons Attribution 4.0 International, see `LICENSE-CC-BY-4.0.txt`.
  Chosen for academic citation: reuse and adaptation are permitted with
  attribution to Aries Drake Hilton (Frozen In Flames), matching how a
  college or journal would cite a published method.
- Likeness and voice assets: no license is granted. Reference twin
  renders, reference voice recordings, and any depiction or reproduction
  of the author's likeness or voice are not included in this repository
  as reusable assets, and all rights in the author's likeness, voice,
  name, and identity are expressly reserved. Generated tone-state WAV
  files in `phonograms/` and `phoneme-array/` are method proofs, not a
  voice license. Source recordings are not in this repository. The
  licenses above cover code, text, and abstract procedural figures only.
  They do not authorize generating, distributing, or commercially using
  the author's likeness or voice.

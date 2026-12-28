# Benchmarks

How well ai-playalong does on recordings it was not built on, measured with [mir_eval](https://github.com/mir-evaluation/mir_eval) and set beside two baselines.

## The data

[GuitarSet](https://zenodo.org/records/3371780) (Q. Xi, R. Bittner, J. Pauwels, X. Ye and J. P. Bello, "GuitarSet: A Dataset for Guitar Transcription", ISMIR 2018), licensed CC BY 4.0. Six guitarists each play 30 lead sheets on an acoustic guitar, as comping and as a solo: five styles (bossa nova, funk, jazz, rock, singer-songwriter), three chord progressions, two tempi. The 180 comping excerpts are used, 91 minutes in all, from the mono microphone recording. Each comes with its lead sheet's chords on the timeline.

The data is not in this repository. Download `annotation.zip` and `audio_mono-mic.zip` from the Zenodo record and unpack each into a folder of its own under one folder, say `data/guitarset/`.

What GuitarSet is not: a band. There are no drums, bass or vocals and no separation, so this measures the chords, the alignment and the doubts on one guitar, with the beats taken from the guitar itself. It says nothing about Demucs or about the stems.

## The split

| Split | Players | Excerpts | Use |
|---|---|---|---|
| calibration | 00, 01, 02 | 90 | weights and thresholds may be tuned here |
| test | 03, 04, 05 | 90 | only measured; nothing is chosen by looking at it |

The split is by player, so a player's touch and guitar sound are in one side only. The lead sheets are the same on both sides: every player plays all 30.

## What is measured

The lead sheet is both the chart and the reference: its chord names, without the times, are written as a chart, and its timeline is what the result is compared with.

- **No chart.** `align(audio)` against the reference: mir_eval's `majmin` and `root`, as seconds right over seconds scored, summed over the split. Beside it, madmom's two chord recognisers.
- **The lead sheet as the chart**, every chord written in order. `align(audio, chart)` against the reference, beside plain DTW over the same chart. The chart is right, so every doubt raised is a false one.
- **The lead sheet written once.** Two of the three progressions are played as one phrase twice; a chart would write the phrase once. Only the aligner can follow that, so it has no baseline.
- **One chord made wrong**, once for each chord of the chart, each in a run of its own: its third swapped (A for Am, E7 for Em7), or the chord swapped for its relative (C for Am). A wrong chord is *found* when doubts cover half a second of it (or half of it, when it is shorter). A doubt is *true* when at least half of it lies on the wrong chord. Recall is wrong chords found over wrong chords; precision is true doubts over all doubts raised on those charts. "Right chord named" asks also that a doubt names the root and third really played.
- **Doubts the playing bears out.** GuitarSet also has a transcription of the chords as they were played. A doubt on a right chart that hears the root and third that transcription has, for most of the doubt's length, is counted apart (`as_played` in the summary): false by the lead sheet, true to the playing.
- **Chord changes.** For each change in the reference, the distance to the nearest change in the result; the median, and the share within 100 ms. A change is a change of root or third (A to A7 is none).

Each ratio comes with the 95% interval of a bootstrap over excerpts (1000 draws).

The baselines:

- **Plain DTW**: the chart as a row of binary chord templates of equal length, warped onto a constant-Q chroma (librosa's, 23 ms frames) with cosine distance and the classic three steps. No jumps, no silence, no doubts.
- **madmom** 0.16.1 (Boeck et al. 2016): its CNN and its deep chroma chord recognisers, each with its CRF. They name the 24 major and minor chords. Their models were trained on other recordings, none from GuitarSet.
- **madmom against the DTW-aligned chart**, for the doubts: every stretch of the DTW alignment where madmom mostly hears another root or third is a doubt. It is the obvious thing to build from parts on the shelf.

Two things to keep in mind when reading the numbers. The reference is the lead sheet, not what each player played: GuitarSet's own transcription of the playing keeps the lead sheet's roots, but agrees with its major or minor quality for only 68% of the scored time (power chords, sus chords, altered chords), so no system can reach 1.0, and some "false" doubts are true to the playing. And the times of the lead sheet follow the click the players heard, not their hands.

## Run it

```sh
pip install -e ".[dev]"
python benchmarks/guitarset.py --data data/guitarset --split calibration --out calibration.json
python benchmarks/report.py calibration.json
```

A split is about 2,300 alignments, some three minutes on 8 cores. It uses up to 8 processes at a lowered priority, so the machine stays usable meanwhile, and one thread in each: sums split between threads round differently, and a doubt that sits right on its margin then comes and goes from one machine to another. `--runs detect,chart` runs only some parts and `--limit 5` only the first excerpts. `--condition noise` or `distortion` makes the audio worse first, and `python benchmarks/report.py --conditions clean.json noise.json` sets such runs side by side.

madmom needs an environment of its own (Python 3.9, numpy under 1.24, a C compiler). There, `python benchmarks/madmom_chords.py --data data/guitarset --out data/guitarset/madmom` writes what it hears, and `--madmom data/guitarset/madmom` adds it to the run above. Without it, the madmom rows are left out.

The summary records the version, the commit and a hash of the sources that decide the result, so a number can be traced to the code that gave it. The summaries of the published numbers are in [`results/`](results/).

## Results: after the third test

Measured at commit `1fdbed9`, the first change made with this benchmark. It changes the doubts alone: each stretch's chord is also set against itself with its other third on a chroma made from the square root of the spectrum, and a chord that fits better than the chart's must fit better on that chroma too. The alignment and the detection are as in 0.1.0.

How it was chosen:

- **On the calibration split only**: which chroma, which test and which margins.
- **Against a rule written before any of it ran.** The change stays only if, on the test split against 0.1.0, the wrong third's F1 (from recall and precision) is higher and the 95% interval of a paired bootstrap of the difference over excerpts is above zero; `majmin` with the chart is not lower by more than 0.01; the false doubts per minute are not up by more than 10%; and the relative's F1 is not lower by more than 0.01.
- **The test split was run once**, on the frozen code, and once more from the commit to write these summaries, with the same numbers.

On the test split the wrong third's F1 goes from 0.278 to 0.417 (the difference: +0.140, 95% interval +0.106 to +0.175), `majmin` stays at 0.762, the false doubts go from 2.14 to 1.77 a minute, and the relative's F1 from 0.361 to 0.373. All four hold, so it is in.

What was tried on the calibration split and left out:

- **Taking each note's overtones out of the spectrum** before folding it into a chroma (as NNLS chroma does, with decays from 0.4 to 0.9) found no more wrong thirds than the plain chroma at the same rate of false alarms. Compressing the spectrum did: at one false alarm in a hundred stretches, 0.43 of the wrong thirds with the plain chroma, 0.53 with its square root.
- **Aligning on the square-root chroma** places the chart worse (`majmin` 0.872, against 0.885).
- **Moving every doubt to the square-root chroma** finds the thirds but loses the relatives through noise (recall 0.47 to 0.33): compressing lifts the noise as well. So the plain chroma still decides those, and the other one only has to agree.

### The test split

Split `test`: players 03, 04, 05, 90 excerpts, 45.7 minutes.

**No chart: the chords detected** (90 excerpts)

| | majmin | root | chord change, median | within 100 ms |
|---|---|---|---|---|
| ai-playalong 0.1.0 | 0.620 (0.553 to 0.678) | 0.650 (0.583 to 0.711) | 203 ms | 31% |
| ai-playalong at 1fdbed9 | 0.620 (0.553 to 0.678) | 0.650 (0.583 to 0.711) | 203 ms | 31% |
| madmom, CNN + CRF | 0.721 (0.669 to 0.771) | 0.737 (0.681 to 0.788) | 133 ms | 38% |
| madmom, deep chroma + CRF | 0.698 (0.639 to 0.755) | 0.711 (0.655 to 0.763) | 134 ms | 40% |

**The lead sheet as the chart, every chord written** (90 excerpts)

| | majmin | root | chord change, median | within 100 ms | false doubts per minute |
|---|---|---|---|---|---|
| ai-playalong 0.1.0 | 0.762 (0.708 to 0.816) | 0.765 (0.711 to 0.813) | 212 ms | 28% | 2.14 |
| ai-playalong at 1fdbed9 | 0.762 (0.708 to 0.816) | 0.765 (0.711 to 0.813) | 212 ms | 28% | 1.77 |
| plain DTW | 0.879 (0.853 to 0.900) | 0.879 (0.853 to 0.901) | 170 ms | 36% | |

**The lead sheet written once where the excerpt plays its phrase twice** (60 excerpts)

| | majmin | root | chord change, median | within 100 ms | false doubts per minute |
|---|---|---|---|---|---|
| ai-playalong 0.1.0 | 0.742 (0.668 to 0.805) | 0.747 (0.677 to 0.810) | 210 ms | 28% | 2.17 |
| ai-playalong at 1fdbed9 | 0.742 (0.668 to 0.805) | 0.747 (0.677 to 0.810) | 210 ms | 28% | 1.65 |

**One chord with the wrong third (major for minor)** (1020 charts, each with one chord wrong)

| | recall | recall, right chord named | precision | doubts |
|---|---|---|---|---|
| ai-playalong 0.1.0 | 0.303 (0.257 to 0.346) | 0.227 (0.185 to 0.274) | 0.257 (0.207 to 0.324) | 1485 |
| ai-playalong at 1fdbed9 | 0.464 (0.411 to 0.521) | 0.403 (0.346 to 0.465) | 0.379 (0.308 to 0.471) | 1439 |
| madmom against the DTW-aligned chart | 0.958 (0.941 to 0.973) | 0.768 (0.716 to 0.815) | 0.247 (0.209 to 0.298) | 3895 |

**One chord swapped for its relative** (1020 charts, each with one chord wrong)

| | recall | recall, right chord named | precision | doubts |
|---|---|---|---|---|
| ai-playalong 0.1.0 | 0.405 (0.357 to 0.455) | 0.348 (0.297 to 0.399) | 0.325 (0.262 to 0.408) | 1691 |
| ai-playalong at 1fdbed9 | 0.385 (0.338 to 0.438) | 0.335 (0.286 to 0.385) | 0.362 (0.287 to 0.456) | 1448 |
| madmom against the DTW-aligned chart | 0.924 (0.899 to 0.945) | 0.767 (0.712 to 0.813) | 0.241 (0.199 to 0.297) | 3857 |

### The calibration split

Split `calibration`: players 00, 01, 02, 90 excerpts, 45.7 minutes.

**No chart: the chords detected** (90 excerpts)

| | majmin | root | chord change, median | within 100 ms |
|---|---|---|---|---|
| ai-playalong 0.1.0 | 0.715 (0.663 to 0.761) | 0.802 (0.759 to 0.840) | 160 ms | 40% |
| ai-playalong at 1fdbed9 | 0.715 (0.663 to 0.761) | 0.802 (0.759 to 0.840) | 160 ms | 40% |
| madmom, CNN + CRF | 0.821 (0.787 to 0.856) | 0.888 (0.863 to 0.911) | 100 ms | 48% |
| madmom, deep chroma + CRF | 0.816 (0.782 to 0.849) | 0.881 (0.858 to 0.902) | 114 ms | 43% |

**The lead sheet as the chart, every chord written** (90 excerpts)

| | majmin | root | chord change, median | within 100 ms | false doubts per minute |
|---|---|---|---|---|---|
| ai-playalong 0.1.0 | 0.885 (0.854 to 0.909) | 0.884 (0.859 to 0.907) | 160 ms | 41% | 1.01 |
| ai-playalong at 1fdbed9 | 0.885 (0.854 to 0.909) | 0.884 (0.859 to 0.907) | 160 ms | 41% | 0.96 |
| plain DTW | 0.933 (0.922 to 0.942) | 0.933 (0.923 to 0.941) | 122 ms | 45% | |

**The lead sheet written once where the excerpt plays its phrase twice** (60 excerpts)

| | majmin | root | chord change, median | within 100 ms | false doubts per minute |
|---|---|---|---|---|---|
| ai-playalong 0.1.0 | 0.862 (0.828 to 0.892) | 0.862 (0.826 to 0.894) | 161 ms | 40% | 1.22 |
| ai-playalong at 1fdbed9 | 0.862 (0.828 to 0.892) | 0.862 (0.826 to 0.894) | 161 ms | 40% | 1.19 |

**One chord with the wrong third (major for minor)** (1020 charts, each with one chord wrong)

| | recall | recall, right chord named | precision | doubts |
|---|---|---|---|---|
| ai-playalong 0.1.0 | 0.272 (0.221 to 0.318) | 0.253 (0.207 to 0.301) | 0.364 (0.287 to 0.477) | 900 |
| ai-playalong at 1fdbed9 | 0.460 (0.401 to 0.513) | 0.444 (0.383 to 0.504) | 0.483 (0.393 to 0.603) | 1083 |
| madmom against the DTW-aligned chart | 0.926 (0.900 to 0.950) | 0.866 (0.830 to 0.897) | 0.300 (0.255 to 0.357) | 3107 |

**One chord swapped for its relative** (1020 charts, each with one chord wrong)

| | recall | recall, right chord named | precision | doubts |
|---|---|---|---|---|
| ai-playalong 0.1.0 | 0.534 (0.483 to 0.588) | 0.452 (0.405 to 0.504) | 0.529 (0.440 to 0.621) | 1300 |
| ai-playalong at 1fdbed9 | 0.528 (0.478 to 0.582) | 0.449 (0.403 to 0.500) | 0.531 (0.443 to 0.628) | 1275 |
| madmom against the DTW-aligned chart | 0.981 (0.970 to 0.991) | 0.853 (0.818 to 0.884) | 0.313 (0.273 to 0.366) | 3200 |

### Through noise and distortion

`--condition noise` adds pink noise 10 dB under the recording, and `--condition distortion` drives it through a soft clipper (a tanh, drive 8) at the same level. These are not part of the rule above. They ask whether what was gained on a clean acoustic guitar is still there on a worse signal. F1 here is from the recall and the precision beside it.

The test split:

| Condition | Version | wrong third: recall, precision, F1 | relative: recall, precision, F1 | false doubts per minute |
|---|---|---|---|---|
| clean | 0.1.0 | 0.303, 0.257, 0.278 | 0.405, 0.325, 0.361 | 2.14 |
| clean | at 1fdbed9 | 0.464, 0.379, 0.417 | 0.385, 0.362, 0.373 | 1.77 |
| noise | 0.1.0 | 0.178, 0.359, 0.238 | 0.342, 0.513, 0.410 | 0.77 |
| noise | at 1fdbed9 | 0.248, 0.467, 0.324 | 0.314, 0.546, 0.399 | 0.61 |
| distortion | 0.1.0 | 0.256, 0.247, 0.251 | 0.407, 0.339, 0.370 | 1.99 |
| distortion | at 1fdbed9 | 0.357, 0.348, 0.352 | 0.383, 0.380, 0.381 | 1.55 |

The calibration split:

| Condition | Version | wrong third: recall, precision, F1 | relative: recall, precision, F1 | false doubts per minute |
|---|---|---|---|---|
| clean | 0.1.0 | 0.272, 0.364, 0.311 | 0.534, 0.529, 0.531 | 1.01 |
| clean | at 1fdbed9 | 0.460, 0.483, 0.471 | 0.528, 0.531, 0.529 | 0.96 |
| noise | 0.1.0 | 0.180, 0.387, 0.246 | 0.469, 0.613, 0.531 | 0.59 |
| noise | at 1fdbed9 | 0.243, 0.544, 0.336 | 0.444, 0.668, 0.533 | 0.39 |
| distortion | 0.1.0 | 0.244, 0.373, 0.295 | 0.524, 0.547, 0.535 | 0.88 |
| distortion | at 1fdbed9 | 0.369, 0.477, 0.416 | 0.512, 0.564, 0.537 | 0.79 |

### Reading them

- **A third to two thirds more wrong thirds are found, at a better precision**, on both splits and in all three conditions. Still, more than half the wrong thirds get no doubt, and through noise three in four.
- **The relatives are found slightly less often, at a better precision**, so their F1 stays within 0.012 of 0.1.0's in every row. It is that much under on the test split through noise, where the better precision does not make up for the relatives lost.
- **Fewer doubts on a right chart** in every row. Of those that remain, GuitarSet's transcription of the playing bears out one in three on the calibration split and one in thirteen on the test split: the player left the lead sheet there.
- **The baseline built from madmom and DTW still finds about twice as many**, raising two and a half to three times the doubts.

## Results: 0.1.0

Measured with the parameters as released in 0.1.0, before anything was tuned on GuitarSet. Until then the weights had been set on synthesized songs and one recording.

### The test split

Split `test`: players 03, 04, 05, 90 excerpts, 45.7 minutes.

**No chart: the chords detected** (90 excerpts)

| | majmin | root | chord change, median | within 100 ms |
|---|---|---|---|---|
| ai-playalong | 0.620 (0.553 to 0.678) | 0.650 (0.583 to 0.711) | 203 ms | 31% |
| madmom, CNN + CRF | 0.721 (0.669 to 0.771) | 0.737 (0.681 to 0.788) | 133 ms | 38% |
| madmom, deep chroma + CRF | 0.698 (0.639 to 0.755) | 0.711 (0.655 to 0.763) | 134 ms | 40% |

**The lead sheet as the chart, every chord written** (90 excerpts)

| | majmin | root | chord change, median | within 100 ms | false doubts per minute |
|---|---|---|---|---|---|
| ai-playalong | 0.762 (0.708 to 0.816) | 0.765 (0.711 to 0.813) | 212 ms | 28% | 2.14 |
| plain DTW | 0.879 (0.853 to 0.900) | 0.879 (0.853 to 0.901) | 170 ms | 36% | |

**The lead sheet written once where the excerpt plays its phrase twice** (60 excerpts)

| | majmin | root | chord change, median | within 100 ms | false doubts per minute |
|---|---|---|---|---|---|
| ai-playalong | 0.742 (0.668 to 0.805) | 0.747 (0.677 to 0.810) | 210 ms | 28% | 2.17 |

**One chord with the wrong third (major for minor)** (1020 charts, each with one chord wrong)

| | recall | recall, right chord named | precision | doubts |
|---|---|---|---|---|
| ai-playalong | 0.303 (0.257 to 0.346) | 0.227 (0.185 to 0.274) | 0.257 (0.207 to 0.324) | 1485 |
| madmom against the DTW-aligned chart | 0.958 (0.941 to 0.973) | 0.768 (0.716 to 0.815) | 0.247 (0.209 to 0.298) | 3895 |

**One chord swapped for its relative** (1020 charts, each with one chord wrong)

| | recall | recall, right chord named | precision | doubts |
|---|---|---|---|---|
| ai-playalong | 0.405 (0.357 to 0.455) | 0.348 (0.297 to 0.399) | 0.325 (0.262 to 0.408) | 1691 |
| madmom against the DTW-aligned chart | 0.924 (0.899 to 0.945) | 0.767 (0.712 to 0.813) | 0.241 (0.199 to 0.297) | 3857 |

### The calibration split

Split `calibration`: players 00, 01, 02, 90 excerpts, 45.7 minutes.

**No chart: the chords detected** (90 excerpts)

| | majmin | root | chord change, median | within 100 ms |
|---|---|---|---|---|
| ai-playalong | 0.715 (0.663 to 0.761) | 0.802 (0.759 to 0.840) | 160 ms | 40% |
| madmom, CNN + CRF | 0.821 (0.787 to 0.856) | 0.888 (0.863 to 0.911) | 100 ms | 48% |
| madmom, deep chroma + CRF | 0.816 (0.782 to 0.849) | 0.881 (0.858 to 0.902) | 114 ms | 43% |

**The lead sheet as the chart, every chord written** (90 excerpts)

| | majmin | root | chord change, median | within 100 ms | false doubts per minute |
|---|---|---|---|---|---|
| ai-playalong | 0.885 (0.854 to 0.909) | 0.884 (0.859 to 0.907) | 160 ms | 41% | 1.01 |
| plain DTW | 0.933 (0.922 to 0.942) | 0.933 (0.923 to 0.941) | 122 ms | 45% | |

**The lead sheet written once where the excerpt plays its phrase twice** (60 excerpts)

| | majmin | root | chord change, median | within 100 ms | false doubts per minute |
|---|---|---|---|---|---|
| ai-playalong | 0.862 (0.828 to 0.892) | 0.862 (0.826 to 0.894) | 161 ms | 40% | 1.22 |

**One chord with the wrong third (major for minor)** (1020 charts, each with one chord wrong)

| | recall | recall, right chord named | precision | doubts |
|---|---|---|---|---|
| ai-playalong | 0.272 (0.221 to 0.318) | 0.253 (0.207 to 0.301) | 0.364 (0.287 to 0.477) | 900 |
| madmom against the DTW-aligned chart | 0.926 (0.900 to 0.950) | 0.866 (0.830 to 0.897) | 0.300 (0.255 to 0.357) | 3107 |

**One chord swapped for its relative** (1020 charts, each with one chord wrong)

| | recall | recall, right chord named | precision | doubts |
|---|---|---|---|---|
| ai-playalong | 0.534 (0.483 to 0.588) | 0.452 (0.405 to 0.504) | 0.529 (0.440 to 0.621) | 1300 |
| madmom against the DTW-aligned chart | 0.981 (0.970 to 0.991) | 0.853 (0.818 to 0.884) | 0.313 (0.273 to 0.366) | 3200 |

### Reading them

- **With a chart that writes every chord, plain DTW places the chords better than the aligner**, on both splits. The aligner's freedom to jump back and to skip costs it here, where the chart has nothing left out, and its half-beat grid rests on beats tracked from a lone guitar. What it gains for that freedom is the third table: a chart written once is followed about as well as one written in full, which DTW cannot do at all.
- **Without a chart, madmom's trained recognisers are about ten points ahead** of the template matching here.
- **The doubts miss most wrong chords**: about three in ten wrong thirds and four or five in ten relatives, and on the test split only a quarter to a third of the doubts raised are on the wrong chord. Pairing madmom with DTW finds nine in ten, by raising two to three times as many doubts, at a precision that is the same or lower.
- **The test players are harder than the calibration players for every system**, madmom included.

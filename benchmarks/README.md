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

A split is about 2,300 alignments, some three minutes on 8 cores. It uses up to 8 processes at a lowered priority, so the machine stays usable meanwhile, and one thread in each: sums split between threads round differently, and a doubt that sits right on its margin then comes and goes from one machine to another. `--runs detect,chart` runs only some parts and `--limit 5` only the first excerpts.

madmom needs an environment of its own (Python 3.9, numpy under 1.24, a C compiler). There, `python benchmarks/madmom_chords.py --data data/guitarset --out data/guitarset/madmom` writes what it hears, and `--madmom data/guitarset/madmom` adds it to the run above. Without it, the madmom rows are left out.

The summary records the version, the commit and a hash of the sources that decide the result, so a number can be traced to the code that gave it. The summaries of the published numbers are in [`results/`](results/).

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

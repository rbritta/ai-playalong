# ai-playalong

[![CI](https://github.com/rbritta/ai-playalong/actions/workflows/ci.yml/badge.svg)](https://github.com/rbritta/ai-playalong/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/ai-playalong)](https://pypi.org/project/ai-playalong/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/rbritta/ai-playalong/blob/main/LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)

**Alpha:** measured on GuitarSet ([the numbers](#how-well-it-does), which two simple baselines beat), on synthesized songs and on one band recording; the API may change.

A Python library and CLI for guitar play-along apps. It splits a recorded song into stems with Demucs, so a player can mute the guitar and play that part. It puts the chords of a chord chart on the song's timeline, and it flags the stretches where the chart and the audio disagree, for a person to settle by ear. The result is a timed chord map (text or JSON) for a player to scroll; there is no player here.

The only trained model is Demucs, for the separation. The beats, the chords and the alignment are signal processing (librosa, numpy) with hand-set weights.

```text
$ ai-playalong align demo/stems --chart demo/chart.txt
key A, 100.2 BPM, tuning +1 cents, chart moved +2 semitones
 0:00.0  0:02.4  A    Verse   G shape
 0:02.4  0:04.8  E    Verse   D shape
 0:04.8  0:07.2  F#m  Verse   Em shape
 ...
 0:21.6  0:24.0  E    Chorus  D shape
 0:24.0  0:26.4  A    Chorus  G shape
 0:26.4  0:28.5  F#m  Chorus  Em shape   ?
 0:28.5  0:31.2  A    Verse   G shape
 ...

1 doubt to settle by ear:
 0:26.4  0:28.5  the chart says F#m (the Em shape), the audio sounds like G
```

The demo's chart has an Em shape there (F#m with the capo on the 2nd fret) where the song plays G. The aligner keeps the chart's chord on that bar and reports what the audio sounds like.

- **Separation.** Demucs `htdemucs_6s`, the model with a guitar stem: drums, bass, vocals, guitar, piano and other, each with its loudness, so a player can hide the instruments the song does not have (an empty stem measures about -50 dB).
- **Charts as people write them.** Chord lines above the lyrics; sections in brackets, as labels in any language, or in ChordPro; `(2x)` on a line or on a section; bar lines, repeat bars, beat slashes and `%`; minor chords in lower case (`am`) beside chords written properly; `Key`, `Capo` and `Tuning` lines; tablature skipped; and the chord spellings of Latin American and European charts (`7M`, `7+`, the degree sign, `(9)`, `H`).
- **Alignment.** The audio decides when each chart chord starts. Charts leave repeats out, so at the end of a section the aligner may go back to the start of any section. The demo's chart writes the verse once, and the song plays it again after the chorus.
- **Doubts.** A stretch where another chord fits the audio clearly better than the chart's is flagged with what the audio sounds like. A variant of the chart's chord (Esus2 or E/G# for E) is not a doubt. Without a chart, the chords are detected, and the unclear ones are flagged.
- **Capo and tuning.** Chord names in the result are the ones that sound; the chart's shapes stay beside them. The chart's capo line and its tuning line (`Eb Ab Db Gb Bb Eb`, `half step down`) both move the shapes. The chart is also tried in the other eleven keys, so a capo the chart forgot to mention shows up as a note.

## Quick start

```sh
pip install ai-playalong
ai-playalong demo demo
ai-playalong align demo/stems --chart demo/chart.txt
```

`ai-playalong demo` synthesizes a 49-second song (guitar, bass and drums) and writes its stems, the mix and a chart. The chart is written for a capo on the 2nd fret. It has the verse once, while the song plays it at the start and again at the end. Its chorus ends on Em where the song plays G. The output above is that run: every bar gets the chord the song plays there, except the one the chart gets wrong, which is the one doubt.

## Use it on a song

```sh
pip install "ai-playalong[separate]"     # Demucs, which brings PyTorch; it also needs ffmpeg on the PATH
ai-playalong separate song.mp3 stems/    # downloads the model (about 55 MB) once; on a CPU, several minutes per song
ai-playalong chart chart.txt             # what was read from the chart
ai-playalong align stems/ --chart chart.txt
ai-playalong align stems/ --json         # no chart: detect the chords
```

Audio is read as WAV, MP3, FLAC or OGG; convert other formats first. `align` also takes one audio file instead of a folder of stems, though the defaults were set on separated stems. `--capo N` overrides the chart's own capo line, and `--transpose N` adds semitones on top of the capo and the chart's tuning line (`-1` for a guitar tuned a half step down when the chart does not say so).

From Python:

```python
from pathlib import Path
from ai_playalong import align, separate

separate("song.mp3", "stems")
result = align("stems", Path("chart.txt"))  # a Path is read; a str is the chart's text
for stretch in result["doubts"]:
    for d in stretch["items"]:
        print(d["start"], d["end"], d["reason"])
```

[`examples/`](examples/) has two charts (plain text and ChordPro) and a script that turns a result into the JSON a play-along player loads.

## The result

| Field | What it is |
|---|---|
| `schema_version` | 1. It goes up when a field is removed or renamed, or changes what it holds; a new field leaves it alone |
| `chords` | the timeline: `start`, `end` (seconds), `chord` (as it sounds), `chart_chord` (as written), `section`, `position` (index into `chart.sequence`), `line` (the chart line, from 1), `heard` (the chord that fits the audio best), `confidence`, `beats`. `N` is silence, with the chart fields, `heard` and `confidence` set to `null`. |
| `doubts` | stretches to listen to, each with `start`, `end` and `items`: `index` into `chords`, `start`, `end`, `expected` (the chart's chord as it sounds), `heard`, `margin` (how much better `heard` fits), `reason` (a sentence in English) |
| `key` | `name`, `correlation`, `margin` over the runner-up, and `ambiguous` when that margin is under 0.05 (often the relative key) |
| `bpm`, `beats` | the tempo, from the steady stretches, and the beat times, from 0 to the end of the song, gaps filled. Above 150 the tracker usually counts the off-beats too, so `bpm` is halved while `beats` keeps every beat found, two per `bpm` beat |
| `tuning_cents` | how far the guitar is from A = 440 Hz |
| `capo`, `tuning_offset` | the capo used (the chart's, or the one passed) and the semitones the chart's tuning line moves it (`-1` for Eb tuning; `None` for a tuning it cannot read, which then counts as standard) |
| `shift` | semitones the chart was moved to sound: `capo` plus `tuning_offset` plus `transpose_by` |
| `shift_check`, `advice` | the shift that fits the audio best (`best`, its `fit`, and `fit_as_placed` for the shift used), and `advice`, a list with a sentence when that shift beats the one used by 0.05 |
| `with_chart`, `coverage`, `duration` | whether a chart was used, the share of the song with a chord, the length |

The same fields are declared as types in [`ai_playalong.result`](src/ai_playalong/result.py) (`AlignResult` and its parts, all `TypedDict`s, exported from the package), and the package is typed throughout (`py.typed`, checked with mypy in strict mode).

`section` is the chart's name for the block. A name that comes back is numbered (`Verse 2`), and chords before any name are `Part 1`.

`confidence` means two things, and neither is a probability. With a chart, it is the chart chord's fit over the best fit any chord has on the same stretch (1 when the chart's chord is the best); a wrong chord that shares two notes with the right one still scores about 0.9, so read the doubts, not this number. Without a chart, it is how clearly the detected chord beats the best chord that is not a variant of it.

## How it works

1. **Beats** from an onset envelope of the drums plus half the rest of the band, with librosa's beat tracker. A gap longer than one and a half beats (an intro without drums, a break) is filled at the song's median beat, from 0 to the end. Each beat is cut in two, and chords change on those half beats.
2. **A chroma per half beat** from guitar, piano and other (constant-Q, 36 bins per octave, at the tuning measured on the guitar), and the lowest notes from the bass stem. Vocals are left out: a melody is not a chord.
3. **A template per chord**: the triad at weight 1, extensions at 0.55, and the lowest note (the root, or the bass of a slash chord) a quarter more. A chord's fit is the cosine with its template, plus 0.18 when its bass note sounds in the bass stem.
4. **A Viterbi pass over the chart's positions.** Each chart chord lasts at least a beat. Then it stays for free, moves to the next for 0.12, or skips one for 0.9. From the last chord of a section it may go to the start of any section for 0.6 (the repeats charts leave out), and from the end of a chart line to the start of any line for 1.2 (a tag, a repeat the recording skips, a song that starts mid-section). Leaving a section anywhere else costs 3.0, so a wrong chord is not explained away by another section that starts with the right one.
5. **Doubts.** Over each stretch, the chart's chord is compared with 108 chords (12 roots: major, minor, 7, m7, maj7, and the triads' two inversions) and with the chart chord's root in twelve qualities (sus2, sus4, 6, add9, dim, aug and the rest). Sevenths and inversions start 0.04 and 0.03 behind, so they win only when they fit clearly better. If the best is not a variant of the chart's chord, fits at least 0.1 better, and still fits 0.05 better on a second chroma made from the square root of the spectrum (where one loud note cannot carry a chord alone), the stretch is a doubt. Otherwise the chord is set against itself with its other third (Am against A) on that second chroma, where a strummed chord's quiet third shows, and 0.04 better is a doubt. Otherwise, a run of at least four beats inside it where some other chord fits 0.3 better is the doubt, with the run's own start and end: a chord the chart leaves out, swallowed by its neighbour.
6. **The other keys.** The same pass runs with the chart moved by -5 to +6 semitones; when one fits 0.05 better on average, `advice` says so.
7. **Without a chart**, the 108 chords are smoothed by a Viterbi pass that prefers to stay, and a chord whose clarity is under 0.25 is a doubt.

## How well it does

Measured on [GuitarSet](https://zenodo.org/records/3371780) (Xi et al., ISMIR 2018, CC BY 4.0): 180 comping excerpts by six guitarists, each with its lead sheet's chords on the timeline. The lead sheet is the chart and the reference. Players 00 to 02 are a calibration set and players 03 to 05 the test set, 90 excerpts and 46 minutes each. These are the test set's numbers: for version 0.1.0, whose weights were set before it ever saw this data, and for the code as it is now, with the doubts tuned on the calibration set.

| On the test set | 0.1.0 | Now | Baseline |
|---|---|---|---|
| Chords detected with no chart (`majmin`) | 0.62 | 0.62 | 0.72, madmom's CNN chord recogniser |
| The lead sheet as the chart, every chord written (`majmin`) | 0.76 | 0.76 | 0.88, plain DTW |
| The lead sheet written once, the phrase played twice (`majmin`) | 0.74 | 0.74 | none: DTW cannot go back |
| A chord change, median distance from the lead sheet's | 212 ms | 212 ms | 170 ms, plain DTW |
| Doubts raised on a chart that is right | 2.1 a minute | 1.8 a minute | |
| A wrong third (A for Am): found, and doubts that are on it | 30%, 26% | 46%, 38% | 96%, 25%: madmom against the DTW-aligned chart |
| A chord swapped for its relative (C for Am): the same | 41%, 33% | 39%, 36% | 92%, 24% |

`majmin` is [mir_eval](https://github.com/mir-evaluation/mir_eval)'s share of the time with the right root and the right major or minor. Both baselines still win where they can run at all: plain DTW places a fully written chart better, and a trained chord recogniser set against that alignment finds twice as many wrong chords or more, by raising 2.7 times as many doubts. What changed after 0.1.0 is the doubts alone: a test of its own for the third, chosen on the calibration set and kept because it passed, on the test set, a rule written down before it ran. Through added noise or distortion the gain holds, from a lower start (a quarter of the wrong thirds found through noise, up from 18%). GuitarSet is one acoustic guitar with no band, so none of this measures the stems or the beats taken from drums. [`benchmarks/`](benchmarks/) has the protocol, the calibration set's numbers, the confidence intervals and the scripts to run it again.

## Related work

Aligning a chord sequence from the web to audio, with jumps for the repeats it leaves out, is McVicar et al.'s *jump alignment* (Using online chord databases to enhance chord recognition, JNMR 2011); Mauch, Fujihara and Goto aligned incomplete internet-style chord annotations to audio for lyrics alignment (SMC 2010, IEEE TASLP 2012). ChordSync (Poltronieri et al., ISMIR 2024) aligns chord annotations with a trained conformer. Chord recognition from audio alone: Chordino / NNLS Chroma (Mauch and Dixon 2010), madmom (Böck et al. 2016) and BTC (Park et al., ISMIR 2019); for beats, beat_this (Foscarin et al., ISMIR 2024). ai-playalong does no learning: it takes a chart as people write it, keeps the guitar's shapes and capo, and hands the disagreements to a person instead of deciding them.

## Limits

- **Guitar first.** The tuning and the key are measured on the guitar stem (on all the harmony when separation left it near silent), and a folder of stems needs one.
- **Weights set by hand, on little.** The weights and margins of 0.1.0 were set on the synthesized songs in the tests and one 4-minute pop-rock recording (75 chord stretches and 8 doubts; a person had settled 4 doubts on that song by ear with an earlier version, and this one flags 2 of those spots). Since then only the doubts' margins were set on data, GuitarSet's calibration set; the alignment and the detection still run on the hand-set weights. [How well it does](#how-well-it-does) is what that gives on recordings it had not seen.
- **Most wrong chords get no doubt.** On GuitarSet's test set, under half the wrong thirds and four in ten relatives are found, and about six doubts in ten are not on the wrong chord. Through noise 10 dB under the guitar, a quarter of the wrong thirds are found.
- **One band recording so far.** GuitarSet is a guitar alone. With drums, bass and separation in the way, the only check is the one song above.
- **A wrong chord at a section's or a line's edge** can be taken for a jump to another section or line that starts with the chord heard. There is no doubt then, and the section name or `line` gives it away.
- **A wrong chord in the middle of a line** is a doubt where it is, but the doubt may cover only the start of its bar when the next chord fits the audio about as well: the rest of the bar goes to that chord.
- **A chord the chart lacks** gets the chart's closest chord and a doubt, as in the demo, rather than the chord the chart should have had there. When it lasts less than four beats inside a longer stretch, it may go unflagged.
- **Edges the audio cannot decide.** When a section ends on the chord the next one starts with, the edge between them is arbitrary (0:21.0 in the demo, where the song changes section at 0:19.2). When neither the chart's chord nor the next one fits a bar, the edge can land a half beat off (0:28.5 in the demo, where the G bar ends at 0:28.8).
- **Detection without a chart** names major, minor, 7, m7, maj7 and the triads' inversions; a sus or add9 chord comes out as the nearest of those.
- **Tempo.** Above 150 BPM the beat tracker usually counts the off-beats too, so the half is reported; a song really played above 150 comes out at half speed. The beat grid assumes a steady tempo where it fills gaps.
- **The key** is Krumhansl's profiles over the guitar's chroma. In minor songs it often comes out as the relative or the parallel key (F for D minor, E for E minor), and `ambiguous` does not catch every such case.
- **Chart languages.** Section labels are read in any language, but the `Key`, `Capo` and `Tuning` lines only in English, and chords only as letters (no Do-Re-Mi). A `(2x)` at the end of a lyric line is not read.
- **Timing.** Beats and chord changes come out about 27 ms late on the synthesized songs (the onset envelope peaks after the attack), and MP3 stems add about 25 ms (the encoder's delay). Neither is corrected yet.
- **Bring your own audio.** It does not download from streaming sites.

## Background

It was pulled out of its author's guitar practice app, which plays a song with the guitar muted, scrolls the chords as they come, and records the author playing along. Comparing such a take with the original guitar (latency, chord by chord, ahead or behind) is the next part to come out, once it is calibrated on real takes.

## License

MIT

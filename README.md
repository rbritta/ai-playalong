# ai-playalong

[![CI](https://github.com/rbritta/ai-playalong/actions/workflows/ci.yml/badge.svg)](https://github.com/rbritta/ai-playalong/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/ai-playalong)](https://pypi.org/project/ai-playalong/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/rbritta/ai-playalong/blob/main/LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)

**Alpha:** tested on synthesized songs and one real recording so far; the API may change.

Play guitar along with a recorded song. ai-playalong splits the song into stems with Demucs, so a player can mute the guitar and play that part; puts the chords of a chord chart on the song's timeline, beat by beat; and flags the stretches where the chart and the audio disagree, for a person to settle by ear.

```text
$ ai-playalong align demo/stems --chart demo/chart.txt
key A (correlation 0.943), 99.4 BPM, tuning +1 cents, chart moved +2 semitones
 0:00.0  0:02.4  A    Verse   G shape
 0:02.4  0:04.8  E    Verse   D shape
 0:04.8  0:07.2  F#m  Verse   Em shape
 ...
 0:21.6  0:24.0  E    Chorus  D shape
 0:24.0  0:26.4  A    Chorus  G shape
 0:26.4  0:28.8  D    Chorus  C shape    ?
 0:28.8  0:31.2  A    Verse   G shape
 ...

1 doubt to settle by ear:
 0:26.4  0:28.8  the chart says D (the C shape), the audio sounds like G
```

- **Separation.** Demucs `htdemucs_6s`, the model with a guitar stem: drums, bass, vocals, guitar, piano and other, each with its loudness, so a player can hide the instruments the song does not have.
- **Charts as people write them.** Chord lines above the lyrics, sections in brackets or as labels, `(2x)` and `x2`, `Key:`, `Capo`, tablature skipped, and the chord spellings of Latin American and European charts (`7M`, `7+`, the degree sign, `(9)`).
- **Alignment.** The audio decides when each chart chord starts. Charts leave repeats out, so the aligner may jump back to the start of any section; the demo's chart writes the verse once, and the song plays it again after the chorus.
- **Doubts.** A stretch where the chart's chord fits the audio much worse than the best chord the audio suggests is flagged with what the audio sounds like. Without a chart, the chords are detected, and the unclear ones are flagged.
- **Capo and tuning.** Chord names in the result are the ones that sound; the chart's shapes stay beside them.

## Try the demo

```sh
pip install ai-playalong
ai-playalong demo demo
ai-playalong align demo/stems --chart demo/chart.txt
```

`ai-playalong demo` synthesizes a 49-second song (guitar, bass and drums) and writes its stems, the mix and a chart. The chart is written for a capo on the 2nd fret. It has the verse once, while the song plays it at the start and again at the end. It also lacks the chorus's last chord, a G. The output above is that run: every bar but one gets the chord the song plays there, and the bar the chart cannot explain is the one doubt.

## Use it on a song

```sh
pip install "ai-playalong[separate]"     # Demucs, which brings PyTorch
ai-playalong separate song.mp3 stems/    # a GPU helps; on a CPU, several minutes per song
ai-playalong chart chart.txt             # what was read from the chart
ai-playalong align stems/ --chart chart.txt
ai-playalong align stems/ --json         # no chart: detect the chords
```

`align` also takes one audio file instead of a folder of stems; the defaults were set on separated stems.

From Python:

```python
from pathlib import Path
from ai_playalong import align, read_chart, separate

separate("song.mp3", "stems")
chart = read_chart(Path("chart.txt").read_text(encoding="utf-8"))
result = align("stems", chart)  # capo=, transpose_by= override the chart's own capo
for stretch in result["doubts"]:
    for d in stretch["items"]:
        print(d["start"], d["end"], d["reason"])
```

## The result

| Field | What it is |
|---|---|
| `chords` | the timeline: `start`, `end` (seconds), `chord` (as it sounds), `chart_chord` (as written), `section`, `position` in the chart, `confidence` (0 to 1), `heard` (what the audio sounds like), `beats`; `N` is silence |
| `doubts` | stretches to listen to, each with `items`: `index` into `chords`, `start`, `end`, `expected`, `heard`, `reason` |
| `key` | `name`, `correlation` and `margin` over the runner-up (Krumhansl-Schmuckler on the guitar stem) |
| `bpm`, `beats` | the tempo and every beat time, from the drums |
| `tuning_cents` | how far the guitar is from A = 440 Hz |
| `shift` | semitones the chart was moved to sound (capo plus `transpose_by`) |
| `with_chart`, `coverage`, `duration` | whether a chart was used, the share of the song with a chord, the length |

## How it works

1. **Beats** from the drums stem (librosa's beat tracker), or from the whole song when there are no drums.
2. **A chroma per beat** from guitar, piano and other (constant-Q, 36 bins per octave, at the tuning measured on the guitar), and the lowest notes from the bass stem.
3. **A template per chord**: the triad at weight 1, extensions at 0.55, the root a little more. A chord's fit to a beat is the cosine with its template plus 0.18 when its bass note sounds in the bass stem.
4. **A Viterbi pass over the chart's positions**: each beat stays on the same chord for free, moves to the next for 0.12, skips one for 0.9, or jumps to the start of any section for 0.6.
5. **Confidence** is the chart chord's fit over the best fit any of 60 chords (12 roots: major, minor, 7, m7, maj7) has on the same beats. Under 0.82 it is a doubt. Without a chart, the 60 chords are smoothed by a Viterbi pass that prefers to stay, and confidence is the margin over the runner-up.

## Limits

- **Guitar first.** The tuning and the key are measured on the guitar stem (on all the harmony when separation left it near silent), and a folder of stems needs one. Bass, piano and vocals are only used to help find the chords.
- **One real song so far.** Besides the synthesized songs in the tests, it was checked on one 4-minute pop-rock recording: 67 chord changes and 4 doubts. The weights and the 0.82 threshold are not calibrated beyond that.
- **Major and minor of the same root can pass.** Synthesized, F# major where the chart says F#m fits 0.88, above the doubt threshold.
- **A chord the chart lacks** gets the chart's closest chord and a doubt, as in the demo, rather than the chord the chart should have had there.
- **Equal neighbours.** When a section ends on the chord the next one starts with, the edge between them is arbitrary (0:17.4 in the demo, where the song changes section at 0:19.2).
- **Detection names five qualities.** With a chart, any chord the parser reads gets a template; without one, a sus, add9 or diminished chord is named as the nearest of major, minor, 7, m7 and maj7.
- **Tempo.** The beat tracker can count double; above 150 BPM the half is reported.
- **Bring your own audio.** It does not download from streaming sites.

## Background

It was pulled out of its author's guitar practice app, which plays a song with the guitar muted, scrolls the chords as they come, and records the author playing along. Comparing such a take with the original guitar (latency, chord by chord, ahead or behind) is the next part to come out, once it is calibrated on real takes.

## License

MIT

# ai-playalong

[![CI](https://github.com/rbritta/ai-playalong/actions/workflows/ci.yml/badge.svg)](https://github.com/rbritta/ai-playalong/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/ai-playalong)](https://pypi.org/project/ai-playalong/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/rbritta/ai-playalong/blob/main/LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)

**Alpha:** tested on synthesized songs and one real recording so far; the API may change.

Play guitar along with a recorded song. ai-playalong splits the song into stems with Demucs, so a player can mute the guitar and play that part. It puts the chords of a chord chart on the song's timeline, and it flags the stretches where the chart and the audio disagree, for a person to settle by ear.

```text
$ ai-playalong align demo/stems --chart demo/chart.txt
key A, 99.4 BPM, tuning +1 cents, chart moved +2 semitones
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

The demo's chart has Em where the song plays G (a G with the capo on the 2nd fret, which is what the shapes assume). The aligner keeps the chart's chord on that bar and reports what the audio sounds like.

- **Separation.** Demucs `htdemucs_6s`, the model with a guitar stem: drums, bass, vocals, guitar, piano and other, each with its loudness, so a player can hide the instruments the song does not have.
- **Charts as people write them.** Chord lines above the lyrics; sections in brackets, as labels in any language, or in ChordPro; `(2x)` on a line or on a section; bar lines, beat slashes and `%`; `Key`, `Capo` and `Tuning` lines; tablature skipped; and the chord spellings of Latin American and European charts (`7M`, `7+`, the degree sign, `(9)`, `H`).
- **Alignment.** The audio decides when each chart chord starts. Charts leave repeats out, so at the end of a section the aligner may go back to the start of any section. The demo's chart writes the verse once, and the song plays it again after the chorus.
- **Doubts.** A stretch where another chord fits the audio clearly better than the chart's is flagged with what the audio sounds like. A variant of the chart's chord (Esus2 or E/G# for E) is not a doubt. Without a chart, the chords are detected, and the unclear ones are flagged.
- **Capo and tuning.** Chord names in the result are the ones that sound; the chart's shapes stay beside them. The chart is also tried in the other eleven keys, so a capo the chart forgot to mention shows up as a note.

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
ai-playalong separate song.mp3 stems/    # downloads the model (about 50 MB) once; on a CPU, several minutes per song
ai-playalong chart chart.txt             # what was read from the chart
ai-playalong align stems/ --chart chart.txt
ai-playalong align stems/ --json         # no chart: detect the chords
```

`align` also takes one audio file instead of a folder of stems; the defaults were set on separated stems. `--capo N` overrides the chart's own capo line, and `--transpose N` adds semitones to it (`-1` for a guitar tuned a half step down).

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
| `chords` | the timeline: `start`, `end` (seconds), `chord` (as it sounds), `chart_chord` (as written), `section`, `position` (index into `chart.sequence`), `line` (the chart line, from 1), `heard` (the chord that fits the audio best), `confidence`, `beats`. `N` is silence, with no chart fields. |
| `doubts` | stretches to listen to, each with `start`, `end` and `items`: `index` into `chords`, `start`, `end`, `expected`, `heard`, `margin` (how much better `heard` fits), `reason` |
| `key` | `name`, `correlation`, `margin` over the runner-up, and `ambiguous` when that margin is under 0.05 (often the relative key) |
| `bpm`, `beats` | the tempo and the beat times, from 0 to the end of the song |
| `tuning_cents` | how far the guitar is from A = 440 Hz |
| `shift` | semitones the chart was moved to sound (capo plus `transpose_by`) |
| `shift_check`, `advice` | the shift that fits the audio best, and a note when it beats the one used |
| `with_chart`, `coverage`, `duration` | whether a chart was used, the share of the song with a chord, the length |

`confidence` means two things. With a chart, it is the chart chord's fit over the best fit any chord has on the same stretch (1 when the chart's chord is the best). Without a chart, it is how clearly the detected chord beats the best chord that is not a variant of it.

## How it works

1. **Beats** from an onset envelope of the drums plus half the rest of the band, with librosa's beat tracker. A gap longer than one and a half beats (an intro without drums, a break) is filled at the song's median beat, from 0 to the end. Each beat is cut in two, and chords change on those half beats.
2. **A chroma per half beat** from guitar, piano and other (constant-Q, 36 bins per octave, at the tuning measured on the guitar), and the lowest notes from the bass stem. Vocals are left out: a melody is not a chord.
3. **A template per chord**: the triad at weight 1, extensions at 0.55, and the lowest note (the root, or the bass of a slash chord) a quarter more. A chord's fit is the cosine with its template, plus 0.18 when its bass note sounds in the bass stem.
4. **A Viterbi pass over the chart's positions**: each beat stays on the same chord for free, moves to the next for 0.12, skips one for 0.9, goes from the last chord of a section to the start of any section for 0.6, or leaves a section in the middle for 3.0.
5. **Doubts.** Over each stretch, the chart's chord is compared with 108 chords (12 roots: major, minor, 7, m7, maj7, and the triads' two inversions) and with the chart chord's root in twelve qualities (sus2, sus4, 6, add9, dim, aug and the rest). Sevenths and inversions start 0.04 and 0.03 behind, so they win only when they fit clearly better. If the best is not a variant of the chart's chord and fits at least 0.1 better, the stretch is a doubt.
6. **The other keys.** The same pass runs with the chart moved by -5 to +6 semitones; when one fits 0.05 better on average, `advice` says so.
7. **Without a chart**, the 108 chords are smoothed by a Viterbi pass that prefers to stay, and a chord whose clarity is under 0.25 is a doubt.

## Related work

Aligning a chord sequence from the web to audio, with jumps for the repeats it leaves out, is McVicar et al.'s *jump alignment* (Using online chord databases to enhance chord recognition, JNMR 2011). ChordSync (Poltronieri et al., ISMIR 2024) aligns chord annotations with a trained conformer. Chord recognition from audio alone: Chordino / NNLS Chroma (Mauch and Dixon 2010), madmom (Böck et al. 2016) and BTC (Park et al., ISMIR 2019); for beats, beat_this (Foscarin et al., ISMIR 2024). ai-playalong does no learning: it takes a chart as people write it, keeps the guitar's shapes and capo, and hands the disagreements to a person instead of deciding them.

## Limits

- **Guitar first.** The tuning and the key are measured on the guitar stem (on all the harmony when separation left it near silent), and a folder of stems needs one.
- **One real song so far.** Besides the synthesized songs in the tests, it was checked on one 4-minute pop-rock recording: 81 chord stretches and 11 doubts. A person had settled 4 doubts on that song by ear with an earlier version; this one flags 2 of those spots. The weights and margins are not calibrated beyond that.
- **Major against minor is close.** On a clean synthesized song, Em where the chart says E fits 0.13 better, near the 0.1 margin; on a recording, a third buried in distortion can go either way.
- **A wrong chord at a section's edge** can be taken for a jump to another section that starts with the chord heard. There is no doubt then, and the section name gives it away.
- **A chord the chart lacks** gets the chart's closest chord and a doubt, as in the demo, rather than the chord the chart should have had there.
- **Equal neighbours.** When a section ends on the chord the next one starts with, the edge between them is arbitrary (0:18.0 in the demo, where the song changes section at 0:19.2).
- **Detection without a chart** names major, minor, 7, m7, maj7 and the triads' inversions; a sus or add9 chord comes out as the nearest of those.
- **Tempo.** Above 150 BPM the beat tracker usually counts the off-beats too, so the half is reported. The beat grid assumes a steady tempo where it fills gaps.
- **The key** can come out as the relative one (C for A minor); `ambiguous` says when.
- **Bring your own audio.** It does not download from streaming sites.

## Background

It was pulled out of its author's guitar practice app, which plays a song with the guitar muted, scrolls the chords as they come, and records the author playing along. Comparing such a take with the original guitar (latency, chord by chord, ahead or behind) is the next part to come out, once it is calibrated on real takes.

## License

MIT

"""Run madmom's two chord recognisers over GuitarSet's comping excerpts, for benchmarks/guitarset.py to compare with.

madmom (Boeck et al. 2016) runs in an environment of its own: version 0.16.1 needs Python 3.9 or older, numpy
under 1.24 and a C compiler. Its models were trained on other data (Isophonics, RWC, Robbie Williams, McGill
Billboard), and their licence is CC BY-NC-SA: they are only run here, never shipped.

- `madmom_cnn`: CNN features and a CRF (Korzeniowski and Widmer, MLSP 2016).
- `madmom_deep_chroma`: the deep chroma extractor and a CRF (Korzeniowski and Widmer, ISMIR 2016).

Both name the 24 major and minor chords and "N". One JSON file per excerpt is written to --out:
{"madmom_cnn": [[start, end, "A:maj"], ...], "madmom_deep_chroma": [...]}.

Usage: python benchmarks/madmom_chords.py --data path/to/guitarset --out path/to/guitarset/madmom
(about half a minute per excerpt on one core; --part 1/8 ... --part 8/8 run side by side share the work).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--part", default="1/1", help="K/N: only every Nth excerpt, starting at the Kth")
    args = ap.parse_args(argv)
    part, parts = (int(x) for x in args.part.split("/"))

    from madmom.audio.chroma import DeepChromaProcessor
    from madmom.features.chords import CNNChordFeatureProcessor, CRFChordRecognitionProcessor, DeepChromaChordRecognitionProcessor

    cnn_features, cnn_decode = CNNChordFeatureProcessor(), CRFChordRecognitionProcessor()
    deep_chroma, deep_decode = DeepChromaProcessor(), DeepChromaChordRecognitionProcessor()
    args.out.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in args.data.rglob("*.wav") if "_comp" in p.name)[part - 1 :: parts]
    for k, wav in enumerate(files, 1):
        name = wav.name[: -len(".wav")]
        name = name[: -len("_mic")] if name.endswith("_mic") else name
        target = args.out / f"{name}.json"
        if not target.is_file():
            found = {
                "madmom_cnn": cnn_decode(cnn_features(str(wav))),
                "madmom_deep_chroma": deep_decode(deep_chroma(str(wav))),
            }
            rows = {system: [[float(a), float(b), str(x)] for a, b, x in segments] for system, segments in found.items()}
            target.write_text(json.dumps(rows), encoding="utf-8")
        print(f"{k} {len(files)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

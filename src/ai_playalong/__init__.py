"""ai-playalong: separate a song, put its chord chart on the timeline, and flag where the chart and the audio disagree."""

from .aligner import align
from .chart import Chart, Section, Slot, read_chart, read_chart_file, tuning_offset
from .chords import Chord, parse_chord, transpose
from .result import RESULT_VERSION, AlignResult, ChordSegment, Doubt, DoubtStretch, Key, ShiftCheck
from .separation import SeparationError, separate

__version__ = "0.1.0"

__all__ = [
    "RESULT_VERSION",
    "AlignResult",
    "Chart",
    "Chord",
    "ChordSegment",
    "Doubt",
    "DoubtStretch",
    "Key",
    "Section",
    "SeparationError",
    "ShiftCheck",
    "Slot",
    "align",
    "parse_chord",
    "read_chart",
    "read_chart_file",
    "separate",
    "transpose",
    "tuning_offset",
    "__version__",
]

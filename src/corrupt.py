"""Kept for the part 1 scripts: the corruptions now live in the sensoraug package (identical at 32 px)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sensoraug.corruptions import *  # noqa: E402,F401,F403
from sensoraug.corruptions import LEVELS, LOW_LIGHT, SENSOR, HELDOUT, ALL  # noqa: E402,F401

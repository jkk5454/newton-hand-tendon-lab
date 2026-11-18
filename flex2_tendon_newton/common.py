"""Pinned vendor inputs and common Flex2 joint naming."""
from pathlib import Path
import importlib.util
import json

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / 'vendor/sim-assets-v1.0.0/xynova_hand_flex2_description'
DEMO = ROOT / 'vendor/Demo-V1.1.0/Xynova_Hand_Flex2_Demo-V1.1.0'
DEMO_ASSETS = DEMO / 'asset/model_source/xynova_flex2'
FINGERS = ('FF', 'MF', 'RF', 'LF')
PASSIVE = [f'{finger}{joint}' for finger in FINGERS for joint in (2, 1)]
GESTURES = json.loads((DEMO / 'demo/isaacsim/xynova_flex2_hand/gestures.json').read_text())


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

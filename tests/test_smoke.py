"""Smoke tests that run without Tesseract, the game, GPU, or Windows APIs.

The real bot needs Windows + Tesseract + the game window, which cannot run in
CI. These tests only guard the pure parts that are safe to import on Linux:
the behavior-tree primitives in ``brain.py`` and the ROI preprocessing in
``state_reader.py`` (which imports ``mss``/``cv2`` but never touches the screen).
"""

import pathlib
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import brain  # noqa: E402
import state_reader  # noqa: E402


class _FixedNode(brain.Node):
    def __init__(self, status):
        super().__init__("Fixed")
        self.status = status

    def tick(self, blackboard):
        return self.status


class GameStateTests(unittest.TestCase):
    def test_defaults(self):
        state = state_reader.GameState()
        self.assertEqual(state.metal_current, 0)
        self.assertEqual(state.metal_max, 1000)
        self.assertEqual(state.energy_max, 9000)
        self.assertFalse(state.is_valid)


class PreprocessRoiTests(unittest.TestCase):
    def test_output_is_binary_and_upscaled(self):
        roi = np.full((49, 72), 40, dtype=np.uint8)
        roi[10:20, 10:40] = 220

        out = state_reader.preprocess_roi(roi)

        self.assertEqual(out.ndim, 2)
        self.assertEqual(out.dtype, np.uint8)
        # cv2.resize(..., fx=2.5, fy=2.5) rounds to 122 or 123 for 49 px.
        self.assertIn(out.shape[0], (122, 123))
        self.assertEqual(out.shape[1], 180)
        values = set(np.unique(out).tolist())
        self.assertTrue(values.issubset({0, 255}), values)


class BehaviorTreeTests(unittest.TestCase):
    def setUp(self):
        self.blackboard = brain.BlackBoard()
        self.S, self.F, self.R = (
            brain.NodeStatus.SUCCESS,
            brain.NodeStatus.FAILURE,
            brain.NodeStatus.RUNNING,
        )

    def test_selector_returns_first_non_failure(self):
        selector = brain.Selector(children=[
            _FixedNode(self.F),
            _FixedNode(self.S),
            _FixedNode(self.F),
        ])
        self.assertEqual(selector.tick(self.blackboard), self.S)

    def test_selector_fails_when_all_children_fail(self):
        selector = brain.Selector(children=[_FixedNode(self.F), _FixedNode(self.F)])
        self.assertEqual(selector.tick(self.blackboard), self.F)

    def test_sequence_stops_on_failure(self):
        sequence = brain.Sequence(children=[_FixedNode(self.S), _FixedNode(self.F)])
        self.assertEqual(sequence.tick(self.blackboard), self.F)

    def test_inverter(self):
        self.assertEqual(
            brain.Inverter(_FixedNode(self.S)).tick(self.blackboard), self.F
        )
        self.assertEqual(
            brain.Inverter(_FixedNode(self.F)).tick(self.blackboard), self.S
        )

    def test_is_state_valid(self):
        node = brain.IsStateValid()
        self.assertEqual(node.tick(self.blackboard), self.F)
        self.blackboard.game_state = state_reader.GameState()
        self.assertEqual(node.tick(self.blackboard), self.F)
        self.blackboard.game_state.is_valid = True
        self.assertEqual(node.tick(self.blackboard), self.S)


if __name__ == "__main__":
    unittest.main()

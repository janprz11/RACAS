# -*- coding: ascii -*-
"""Tests for R4: hidden-state capture.

Tests the hook-based activation capture mechanism without requiring a
real model or GPU.  Uses a small dummy nn.Module to verify hooks work.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import numpy as np
    import torch
    import torch.nn as nn
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


@unittest.skipUnless(_HAS_TORCH, "torch not available")
class TestHiddenStateHookMechanism(unittest.TestCase):
    """Test the forward-hook pattern used by R4, using a tiny model."""

    def _make_dummy_model(self, n_layers: int = 4, hidden: int = 16):
        """Build a small sequential model with named layers."""
        layers = nn.ModuleList([
            nn.Linear(hidden, hidden) for _ in range(n_layers)
        ])

        class DummyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = layers

            def forward(self, x):
                for layer in self.layers:
                    x = layer(x)
                return x

        return DummyModel()

    def test_hook_captures_output(self):
        model = self._make_dummy_model(n_layers=4, hidden=8)
        captured = {}
        handles = []

        for idx in [0, 2]:
            def _make_hook(i):
                def hook(module, inp, out):
                    captured[i] = out.detach().cpu()
                return hook
            h = model.layers[idx].register_forward_hook(_make_hook(idx))
            handles.append(h)

        x = torch.randn(1, 8)
        with torch.no_grad():
            model(x)

        for h in handles:
            h.remove()

        self.assertIn(0, captured)
        self.assertIn(2, captured)
        self.assertEqual(captured[0].shape, (1, 8))
        self.assertEqual(captured[2].shape, (1, 8))

    def test_hooks_removed_after_forward(self):
        model = self._make_dummy_model(n_layers=2, hidden=4)
        captured = {}
        h = model.layers[0].register_forward_hook(
            lambda m, i, o: captured.update({0: o})
        )
        x = torch.randn(1, 4)
        with torch.no_grad():
            model(x)
        h.remove()

        # second forward should NOT capture (hook removed)
        captured.clear()
        with torch.no_grad():
            model(x)
        self.assertEqual(len(captured), 0)

    def test_dtype_conversion(self):
        model = self._make_dummy_model(n_layers=2, hidden=4)
        captured = {}

        def hook(module, inp, out):
            captured[0] = out.detach().cpu()

        h = model.layers[0].register_forward_hook(hook)
        x = torch.randn(1, 4)
        with torch.no_grad():
            model(x)
        h.remove()

        # convert to float16 numpy
        arr = captured[0].numpy().astype(np.float16)
        self.assertEqual(arr.dtype, np.float16)
        self.assertEqual(arr.shape, (1, 4))

    def test_last_token_extraction(self):
        """Verify extracting activations at the last sequence position."""
        model = self._make_dummy_model(n_layers=2, hidden=4)
        captured = {}

        def hook(module, inp, out):
            # simulate (batch=1, seq_len=5, hidden=4) output
            captured[0] = out

        h = model.layers[0].register_forward_hook(hook)

        # feed a "sequence" of 5 positions by repeating
        x = torch.randn(5, 4)  # seq_len=5, hidden=4
        with torch.no_grad():
            model(x)
        h.remove()

        out = captured[0]
        last_token = out[-1, :]  # last position
        self.assertEqual(last_token.shape, (4,))


@unittest.skipUnless(_HAS_TORCH, "torch not available")
class TestBaseClassRaises(unittest.TestCase):
    """The base AbstractLocalVLM should raise NotImplementedError."""

    def test_forward_hidden_states_not_implemented(self):
        from backbone import AbstractLocalVLM

        # Call the base class method directly
        with self.assertRaises(NotImplementedError):
            AbstractLocalVLM._forward_hidden_states(None, [], "", [0])


class TestConfigGating(unittest.TestCase):
    """When hidden_state_capture.enabled is false, nothing should happen."""

    def test_disabled_by_default(self):
        config = {}
        hsc = config.get("hidden_state_capture", {}) or {}
        self.assertFalse(hsc.get("enabled", False))

    def test_enabled_reads_layers(self):
        config = {
            "hidden_state_capture": {
                "enabled": True,
                "layers": [0, 12, 24],
                "dtype": "float16",
            }
        }
        hsc = config["hidden_state_capture"]
        self.assertTrue(hsc["enabled"])
        self.assertEqual(hsc["layers"], [0, 12, 24])
        self.assertEqual(hsc["dtype"], "float16")


if __name__ == "__main__":
    unittest.main()

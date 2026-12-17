import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
from restore_engine import RestorationEngine, RestoreSettings


class AdjustmentTests(unittest.TestCase):
    def test_neutral_color_only_and_alpha(self):
        source = Image.fromarray(np.random.default_rng(12).integers(0, 256, (32, 32, 4), dtype=np.uint8))
        engine = RestorationEngine()
        with patch.object(engine, "enhance") as enhance:
            np.testing.assert_array_equal(np.asarray(engine.adjust(source)), np.asarray(source))
            altered = engine.adjust(source, brightness=1.1, saturation=.8, warmth=.4)
            enhance.assert_not_called()
        np.testing.assert_array_equal(np.asarray(altered)[:, :, 3], np.asarray(source)[:, :, 3])
        self.assertFalse(np.array_equal(np.asarray(altered)[:, :, :3], np.asarray(source)[:, :, :3]))

    def test_repairs_never_enhance_even_with_legacy_settings(self):
        image = Image.new("RGB", (32, 32), "gray")
        mask = np.zeros((32, 32), bool)
        mask[8:16, 8:16] = True
        engine = RestorationEngine()
        with patch.object(engine, "neural_fill", return_value=image.copy()), patch.object(engine, "enhance") as enhance:
            for mode in ("bar", "mosaic"):
                result = engine.automatic(image, RestoreSettings(mode=mode, scale=4, strength=1), override_mask=mask)
                self.assertEqual(result.image.size, image.size)
            enhance.assert_not_called()

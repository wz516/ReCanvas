import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from restore_engine import RestorationEngine, load_image, local_fill, dark_candidates, save_png


class RestoreTests(unittest.TestCase):
    def test_asymmetric_tiles_stitch_without_shift(self):
        class FakeSession:
            def get_inputs(self):
                return [type("Input", (), {"name": "input"})()]

            def run(self, _, feeds):
                return [np.repeat(np.repeat(feeds["input"], 4, axis=2), 4, axis=3)]

        pixels = np.random.default_rng(12).integers(0, 256, (189, 293, 3), dtype=np.uint8)
        engine = RestorationEngine()
        engine.session = lambda _: FakeSession()
        result = engine.enhance(Image.fromarray(pixels), scale=4, strength=1)
        expected = np.repeat(np.repeat(pixels, 4, axis=0), 4, axis=1)
        np.testing.assert_array_equal(np.asarray(result), expected)

    def test_local_fill_preserves_outside_and_alpha(self):
        pixels = np.full((80, 80, 4), 180, np.uint8)
        pixels[:, :, 3] = np.arange(80, dtype=np.uint8)[None, :]*3
        expected = pixels.copy()
        pixels[30:40, 30:40, :3] = 0
        mask = np.zeros((80, 80), bool)
        mask[30:40, 30:40] = True
        output = np.asarray(local_fill(Image.fromarray(pixels), mask))
        np.testing.assert_array_equal(output[~mask], pixels[~mask])
        np.testing.assert_array_equal(output[:, :, 3], pixels[:, :, 3])
        self.assertLess(np.abs(output[mask, :3].astype(float)-expected[mask, :3]).mean(), 5)

    def test_transparent_dark_pixels_are_not_candidates(self):
        pixels = np.zeros((24, 24, 4), np.uint8)
        pixels[:12, :, 3] = 255
        mask = dark_candidates(Image.fromarray(pixels))
        self.assertTrue(mask[:12].all())
        self.assertFalse(mask[12:].any())

    def test_full_mask_rejected(self):
        with self.assertRaises(ValueError):
            local_fill(Image.new("RGB", (20, 20)), np.ones((20, 20), bool))

    def test_save_does_not_overwrite_and_keeps_alpha(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"中文图片.png"
            source = Image.new("RGBA", (20, 20), (20, 40, 60, 100))
            save_png(source, path)
            np.testing.assert_array_equal(np.asarray(load_image(path)), np.asarray(source))
            with self.assertRaises(FileExistsError):
                save_png(Image.new("RGB", (1, 1)), path)
            with self.assertRaises(ValueError):
                save_png(source, path, path)


if __name__ == "__main__":
    unittest.main()

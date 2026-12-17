import unittest
import numpy as np
from PIL import Image
from restore_engine import RestorationEngine, harmonize_patch, blend_adjustment


class SeamTests(unittest.TestCase):
    def test_transparent_or_damaged_context_is_not_used(self):
        original = np.full((64,64,3), 100, np.uint8)
        predicted = np.full_like(original, 150)
        mask = np.zeros((64,64), bool); mask[20:30,20:40] = True
        visible = np.ones_like(mask); visible[19,25] = False
        np.testing.assert_array_equal(harmonize_patch(original,predicted,mask,mask,visible),predicted)

    def test_selected_enhancement_protects_outside_and_alpha(self):
        base = Image.new("RGBA", (64,64), (50,60,70,123))
        adjusted = Image.new("RGBA", (64,64), (150,160,170,255))
        mask = np.zeros((64,64),bool);mask[20:40,20:40] = True
        result = np.asarray(blend_adjustment(base,adjusted,mask))
        np.testing.assert_array_equal(result[~mask],np.asarray(base)[~mask])
        np.testing.assert_array_equal(result[:,:,3],np.asarray(base)[:,:,3])
        self.assertGreater(result[30,30,0],result[20,20,0])

    def test_flat_patch_matches_surroundings_without_touching_outside(self):
        pixels = np.full((256, 256, 4), (180, 150, 120, 211), np.uint8)
        mask = np.zeros((256, 256), bool)
        mask[100:124, 70:180] = True
        pixels[mask, :3] = 0
        class Session:
            def run(self, *args):
                predicted = np.full((1,256,256,3), (210,130,100), np.float32)
                return [predicted / 127.5 - 1]
        engine = RestorationEngine()
        engine.session = lambda _: Session()
        result = np.asarray(engine.neural_fill(Image.fromarray(pixels), mask))
        np.testing.assert_array_equal(result[~mask], pixels[~mask])
        np.testing.assert_array_equal(result[:,:,3], pixels[:,:,3])
        error = np.abs(result[mask,:3].astype(float) - (180,150,120)).mean()
        self.assertLess(error, 3, f"Visible patch color error: {error}")

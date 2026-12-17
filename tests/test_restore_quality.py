import unittest
import numpy as np
from PIL import Image
from restore_mosaic import lattice,exact_grids,rebuild
from restore_detection import detect_regions
from restore_engine import RestoreSettings


class QualityTests(unittest.TestCase):
    def test_offset_grid_and_strict_review(self):
        rng=np.random.default_rng(21)
        image=rng.integers(0,256,(100,120,3),dtype=np.uint8)
        image[7:87,13:93]=rng.integers(0,256,(10,10,3),dtype=np.uint8).repeat(8,0).repeat(8,1)
        self.assertEqual(exact_grids(image),[(13,7,93,87)])
        selected=np.zeros(image.shape[:2],bool)
        selected[7:87,13:93]=True
        self.assertEqual(lattice(image,selected),(8,5,7))
        def empty(a):
            return dict(class_ids=[],scores=[],masks=np.zeros((*a.shape[:2],0),bool))
        strict=detect_regions(Image.fromarray(image),RestoreSettings(mode="mosaic",confidence=.95),empty)
        self.assertFalse(strict.mask.any())
        np.testing.assert_array_equal(strict.review,selected)

    def test_grid_correction_and_no_grid(self):
        rng=np.random.default_rng(19)
        data=rng.integers(50,200,(8,9,3),dtype=np.uint8).repeat(6,0).repeat(6,1)
        mask=np.ones(data.shape[:2],bool)
        fixed,grid=rebuild(None,data,np.full_like(data,100),mask,False)
        self.assertEqual(grid,(6,0,0))
        self.assertLess(np.abs(fixed.reshape(8,6,9,6,3).mean((1,3))-data[::6,::6]).mean(),3)
        self.assertIsNone(lattice(np.full_like(data,80),mask))

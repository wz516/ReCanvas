import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image, ImageDraw
from restore_detection import bar_candidates, detect_regions, local_windows
from restore_engine import RestoreSettings


def empty(pixels):
    return {"class_ids":np.array([],int),"scores":np.array([]),
            "masks":np.zeros((*pixels.shape[:2],0),bool)}


class SmallTargetTests(unittest.TestCase):
    def test_small_bar_standard_vs_strict_and_fast(self):
        pixels=np.full((1200,900,3),230,np.uint8)
        pixels[594:606,410:506]=0
        image=Image.fromarray(pixels)
        fast=detect_regions(image,RestoreSettings(detail=False),empty)
        self.assertFalse(fast.mask.any())
        standard=detect_regions(image,RestoreSettings(),empty)
        self.assertTrue(standard.mask[594:606,410:506].all())
        self.assertEqual(standard.rule_count,1)
        strict=detect_regions(image,RestoreSettings(confidence=.95),empty)
        self.assertFalse(strict.mask.any())
        self.assertTrue(strict.review[594:606,410:506].all())

    def test_native_coordinate_mapping_and_repeat_masks(self):
        pixels=np.full((1200,900,3),230,np.uint8)
        pixels[600:640,400:440]=0
        def scale_sensitive(patch):
            if max(patch.shape[:2])>768:
                return empty(patch)
            mask=patch.max(2)<30
            return {"class_ids":[2,2],"scores":[.99,.98],"masks":np.stack([mask,mask],axis=2)}
        image=Image.fromarray(pixels)
        detected=detect_regions(image,RestoreSettings(mode="mosaic"),scale_sensitive)
        self.assertTrue(detected.mask[600:640,400:440].all())
        self.assertEqual(int(detected.mask.sum()),44*44)
        self.assertFalse(detected.mask[:500].any())

    def test_crop_edge_predictions_are_not_merged(self):
        pixels=np.full((1200,900,3),230,np.uint8)
        pixels[600:640,400:440]=0
        def edge(patch):
            if max(patch.shape[:2])>768:return empty(patch)
            masks=np.zeros((*patch.shape[:2],1),bool);masks[:10,:,0]=True
            return {"class_ids":[2],"scores":[.99],"masks":masks}
        detected=detect_regions(Image.fromarray(pixels),RestoreSettings(mode="mosaic"),edge)
        self.assertFalse(detected.mask.any())

    def test_normal_dark_shapes_and_border_not_rules(self):
        image=Image.new("RGB",(1200,900),"white");draw=ImageDraw.Draw(image)
        draw.rectangle((20,20,1180,880),outline="black",width=8)
        draw.ellipse((80,80,400,400),fill="black")
        draw.line((500,300,900,300),fill="black",width=2)
        draw.polygon([(300,600),(900,600),(1000,800)],fill="black")
        self.assertEqual(bar_candidates(np.asarray(image)),[])

    def test_roi_limit_and_alpha_exclusion(self):
        pixels=np.full((1600,1600,3),230,np.uint8)
        for y in range(50,1500,200):
            for x in range(50,1500,200):pixels[y:y+12,x:x+60]=0
        boxes=local_windows(pixels,bar_candidates(pixels))
        self.assertLessEqual(len(boxes),8)
        self.assertEqual(len(boxes),len(set(boxes)))
        rgba=Image.fromarray(pixels).convert("RGBA");rgba.putalpha(0)
        result=detect_regions(rgba,RestoreSettings(),empty)
        self.assertFalse(result.mask.any())
        self.assertEqual(result.rule_count,0)


if __name__ == "__main__":unittest.main()

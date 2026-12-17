import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
from restore_engine import RestorationEngine, RestoreSettings, detection_masks
import config


class AutoTests(unittest.TestCase):
    def test_class_scores_expansion_and_alpha(self):
        image=Image.new("RGBA",(40,40),(20,30,40,255))
        pixels=np.array(image)
        pixels[:8,:,3]=0
        image=Image.fromarray(pixels)
        masks=np.zeros((40,40,3),bool)
        masks[6:12,6:12,0]=True
        masks[20:24,20:24,1]=True
        masks[30:35,30:35,2]=True
        data={"class_ids":[1,1,2],"scores":[.9,.8,.99],"masks":masks}
        active,review=detection_masks(image,data,RestoreSettings())
        self.assertFalse(active[:8].any())
        self.assertTrue(active[8,4])
        self.assertTrue(review[20,20])
        self.assertFalse(active[30,30])
        strict,_=detection_masks(image,data,RestoreSettings(confidence=.95))
        self.assertFalse(strict.any())
        mosaic,_=detection_masks(image,data,RestoreSettings(mode="mosaic"))
        self.assertTrue(mosaic[30,30])

    def test_mosaic_preserves_input_information(self):
        class Session:
            def __init__(self): self.feeds=None
            def run(self,outputs,feeds):
                self.feeds=feeds
                return [np.zeros((1,256,256,3),np.float32)]
        image=Image.new("RGBA",(32,32),(170,120,90,123))
        mask=np.zeros((32,32),bool)
        mask[10:20,10:20]=True
        engine=RestorationEngine()
        session=Session()
        seen=[]
        engine.session=lambda path: (seen.append(path) or session)
        for mosaic in [False,True]:
            out=engine.neural_fill(image,mask,mosaic=mosaic)
            hole=session.feeds["Placeholder_2:0"]==0
            values=session.feeds["Placeholder:0"][hole]
            self.assertTrue(np.all(values == -1) if not mosaic else np.all(values > -1))
            self.assertEqual(seen[-1],config.deepcreampy_mosaic_model if mosaic else config.deepcreampy_bar_model)
            np.testing.assert_array_equal(np.asarray(out)[~mask],np.asarray(image)[~mask])
            np.testing.assert_array_equal(np.asarray(out)[:,:,3],np.asarray(image)[:,:,3])

    def test_no_target_and_fixed_source(self):
        image=Image.new("RGB",(20,20),"white")
        data={"class_ids":[],"scores":[],"masks":np.zeros((20,20,0),bool)}
        engine=RestorationEngine()
        with patch("detector.detect_image",return_value=data), patch.object(engine,"enhance",return_value=image.copy()) as enhance:
            bar=engine.automatic(image,RestoreSettings())
            enhance.assert_not_called()
            np.testing.assert_array_equal(np.asarray(bar.image),np.asarray(image))
            result=engine.automatic(image,RestoreSettings(mode="mosaic"))
            self.assertIn("原图保持不变",result.summary)
            enhance.assert_not_called()


if __name__ == "__main__":
    unittest.main()

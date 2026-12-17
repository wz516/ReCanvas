import unittest
import numpy as np
from PIL import Image
from restore_lama import fill


class LamaTests(unittest.TestCase):
    def test_native_scale_mask_alpha_and_compositing(self):
        class Session:
            def run(self, _, feed):
                self.feed=feed
                return [np.full((1,3,512,512),.7,np.float32)]
        session=Session()
        class Engine:
            def session(self,path): return session
        source=np.full((200,300,4),(80,100,120,180),np.uint8)
        source[:10,:,3]=0
        mask=np.zeros((200,300),bool);mask[:50,60:100]=True
        original_mask=mask.copy()
        result=np.array(fill(Engine(),Image.fromarray(source),mask))
        visible_mask=mask & (source[:,:,3]>0)
        np.testing.assert_array_equal(result[~visible_mask],source[~visible_mask])
        np.testing.assert_array_equal(result[:,:,3],source[:,:,3])
        np.testing.assert_array_equal(mask,original_mask)
        self.assertEqual(session.feed['mask'].shape,(1,1,512,512))
        self.assertEqual(session.feed['mask'].sum(),visible_mask.sum())
        self.assertTrue((result[visible_mask,:3]==178).all())

    def test_no_target_does_not_load_model(self):
        image=Image.new('RGB',(30,30),'white')
        np.testing.assert_array_equal(np.asarray(fill(None,image,np.zeros((30,30),bool))),np.asarray(image))

    def test_nonfinite_result_rejected(self):
        class Session:
            def run(self,*args):return [np.full((1,3,512,512),np.nan)]
        class Engine:
            def session(self,path):return Session()
        mask=np.zeros((40,40),bool);mask[10:20,10:20]=True
        with self.assertRaises(ValueError):fill(Engine(),Image.new('RGB',(40,40)),mask)

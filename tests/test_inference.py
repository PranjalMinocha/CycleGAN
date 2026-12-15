import sys
import unittest
from pathlib import Path
import tempfile
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from inference import InstanceNormalization, preprocess, rgb8

class InferenceTests(unittest.TestCase):
 def test_custom_normalization_matches_independent_numpy_formula(self):
  x=np.random.default_rng(12).normal(size=(2,5,7,3)).astype(np.float32)*.01
  layer=InstanceNormalization(epsilon=.001)
  layer(x)
  gamma=np.array([1.3,.8,2.1],np.float32);beta=np.array([.1,-.4,.7],np.float32)
  layer.set_weights([gamma,beta])
  expected=(x-x.mean(axis=(1,2),keepdims=True))/(x.std(axis=(1,2),keepdims=True)+.001)*gamma+beta
  np.testing.assert_allclose(np.asarray(layer(x)),expected,rtol=2e-5,atol=2e-6)
  wrong=(x-x.mean(axis=(1,2),keepdims=True))/np.sqrt(x.var(axis=(1,2),keepdims=True)+.001)*gamma+beta
  self.assertGreater(np.max(np.abs(expected-wrong)),.1)
 def test_constant_feature_maps_remain_finite(self):
  x=np.ones((1,4,4,3),np.float32)*7
  out=np.asarray(InstanceNormalization()(x))
  np.testing.assert_array_equal(out,np.zeros_like(x))
 def test_preprocessing_preserves_nearest_rgb_and_original_scaling(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'sample.png';Image.fromarray(np.array([[0,255],[128,64]],np.uint8)).save(p)
   x=preprocess(p)
   self.assertEqual(x.shape,(256,256,3));self.assertEqual(x.dtype,np.float32)
   np.testing.assert_array_equal(x[0,0],[-1,-1,-1]);np.testing.assert_array_equal(x[-1,0],np.repeat(np.float32((128-127.5)/127.5),3))
   self.assertEqual(float(x[0,-1,0]),1.)
 def test_display_conversion_clips_without_modifying_inference(self):
  x=np.array([-2.,-1.,0.,1.,2.],np.float32);copy=x.copy()
  np.testing.assert_array_equal(rgb8(x),[0,0,128,255,255]);np.testing.assert_array_equal(x,copy)

if __name__=='__main__':unittest.main()

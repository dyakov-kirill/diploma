import unittest
import numpy as np
from online import tilt, fit_offset, history_slice, population

class TestOnline(unittest.TestCase):
    def setUp(self):
        self.x=np.tile([[.94,.01,.05],[.88,.02,.10]],(3,1,1))
    def test_equal_default_and_valid_curves(self):
        for d in (0,-.69,.69):
            y=tilt(self.x,d)
            np.testing.assert_array_equal(y[:,:,1],self.x[:,:,1])
            np.testing.assert_allclose(y.sum(2),1)
            np.testing.assert_array_less(-1e-14,np.diff(y[:,:,2],axis=1))
        np.testing.assert_allclose(tilt(self.x,0),self.x)
        self.assertGreater(tilt(self.x,.69)[0,-1,2],self.x[0,-1,2])
    def test_history_cutoff_entry_and_future_event(self):
        i,d,e=history_slice(np.array([1,4,5,6,7]),np.array([6,3,1,1,1]),np.array([1,2,2,2,2]),target=7,window=9,h=6)
        np.testing.assert_array_equal(i,[0,1,2])
        np.testing.assert_array_equal(d,[5,2,1])
        np.testing.assert_array_equal(e,[0,0,2])
    def test_likelihood_reacts_to_prepay(self):
        x=np.tile(self.x[:1],(3000,1,1)); d=np.full(3000,2); w=np.ones(3000)
        e=np.zeros(3000,int); e[:300]=2; e[300:360]=1
        self.assertAlmostEqual(fit_offset(x,d,e,w),0,places=5)
        e[:500]=2
        self.assertGreater(fit_offset(x,d,e,w),.3)
    def test_full_maturity_is_independent_of_realized_duration(self):
        i,d,e=population(np.array([0,5]),np.array([1,1]),np.array([2,2]),target=8,mature=True,h=6)
        np.testing.assert_array_equal(i,[0])
        np.testing.assert_array_equal(e,[2])

if __name__=='__main__': unittest.main()

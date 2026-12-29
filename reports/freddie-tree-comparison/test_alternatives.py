import unittest
import numpy as np
from alternatives import endpoint, pick

class Alternatives(unittest.TestCase):
    def test_competing_cumulative_incidence(self):
        y=endpoint(np.array([[.80,.05,.15],[.80,.05,.15]]),2)
        np.testing.assert_allclose(y,[[.64,.09,.27]])
    def test_reject_invalid_probabilities(self):
        with self.assertRaises(ValueError): endpoint(np.array([[1,.1,.1]]),1)
    def test_validation_selection(self):
        self.assertEqual(pick([(.2,'A'),(.1,'B'),(.15,'C')]),'B')
if __name__=='__main__': unittest.main()

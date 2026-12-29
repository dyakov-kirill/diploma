import unittest
from io import StringIO
import numpy as np
import pandas as pd
from spread import attach, read_rates

class Rates(unittest.TestCase):
    def setUp(self):
        self.r = read_rates(StringIO('observation_date,MORTGAGE30US\n2024-12-19,6.6\n2024-12-26,6.85\n2025-01-02,6.91\n'))
    def test_future_and_embargo(self):
        d=pd.DataFrame({'prediction_date':pd.to_datetime(['2025-01-01','2025-01-02','2025-01-09']),
                        'rate':[7.,7.,6.]})
        f=attach(d,self.r)
        np.testing.assert_allclose(f.refi_spread_pp,[.4,.15,-.91])
        self.assertEqual(list(f.index),list(d.index))
    def test_missing_loan_rate_not_zero(self):
        d=pd.DataFrame({'prediction_date':pd.to_datetime(['2025-01-02']),'rate':[np.nan]})
        self.assertTrue(np.isnan(attach(d,self.r).refi_spread_pp.iloc[0]))
    def test_stale_and_duplicate_reject(self):
        d=pd.DataFrame({'prediction_date':pd.to_datetime(['2025-03-01']),'rate':[7.]})
        with self.assertRaises(ValueError): attach(d,self.r)
        with self.assertRaises(ValueError):
            read_rates(StringIO('observation_date,MORTGAGE30US\n2024-12-19,6.6\n2024-12-19,6.9\n'))

if __name__=='__main__': unittest.main()

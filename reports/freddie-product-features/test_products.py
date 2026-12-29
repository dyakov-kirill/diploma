from io import BytesIO
import unittest
import numpy as np
import pandas as pd
from products import decode, enjoin

class Products(unittest.TestCase):
    def line(self,dti='999',purpose='C',term='360',id='loan1',width=31):
        a=['']*width
        for i,k in {9:dti,19:id,20:purpose,21:term}.items(): a[i]=k
        return ('|'.join(a)+'\n').encode()
    def test_sentinels_and_column_order(self):
        a=decode(BytesIO(self.line()+self.line('32','P','180','loan2')),31)
        self.assertTrue(np.isnan(a.iloc[0].dti))
        self.assertEqual(list(a.iloc[1]),['loan2',32,'P',180])
    def test_reject_unknown_and_duplicate(self):
        for payload in (self.line(purpose='X'), self.line()*2, self.line(dti='133'), self.line(width=30)):
            with self.assertRaises(ValueError): decode(BytesIO(payload),31)
    def test_join_missing_fails(self):
        a=decode(BytesIO(self.line()),31)
        with self.assertRaises(ValueError):
            enjoin(pd.DataFrame({'loan_id':['loan2']}),a)

if __name__=='__main__': unittest.main()

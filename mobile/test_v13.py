import unittest
import tempfile
import time
from pathlib import Path
import numpy as np
from research_v13 import dataset, experiment, evaluate
from registry_v13 import initialize, connect, record_forecast, settle, review

class ResearchTests(unittest.TestCase):
    def test_features_no_future(self):
        rng=np.random.default_rng(42)
        rows=np.column_stack((np.arange(3000)*60,1+np.cumsum(rng.normal(0,.0001,3000))))
        t,x,y=dataset(rows)
        changed=rows.copy()
        changed[2000:,1]+=1
        t2,x2,y2=dataset(changed)
        np.testing.assert_array_equal(x[t<rows[2000,0]],x2[t2<rows[2000,0]])
        for kind in ('ridge','logistic','centroid'):
            result=experiment((t,x,y,kind))
            self.assertIn('accepted',result)
    def test_nonoverlap(self):
        result=evaluate(np.arange(6)*60,np.ones(6),np.ones(6),.5)
        self.assertEqual(result['wins'],2)
    def test_registry(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'registry.db'
            initialize(path)
            now=int(time.time())
            model={'kind':'ridge','weights':[1]+[0]*8,'threshold':.5}
            with connect(path) as db:
                db.execute('INSERT INTO candidates VALUES(?,?,?,?,?)',('test',now,now-360,json.dumps(model),'shadow'))
            self.assertTrue(record_forecast(path,'test',now,1.1,np.zeros(8)))
            self.assertFalse(record_forecast(path,'test',now,1.1,np.zeros(8)))
            with connect(path) as db:
                db.execute('UPDATE forecasts SET epoch=?',(now-180,))
            settle(path,now,1.2)
            self.assertEqual(review(path)[0]['wins'],1)

if __name__=='__main__':
    unittest.main()

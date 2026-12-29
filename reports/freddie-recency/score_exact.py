from pathlib import Path
import argparse, json
import numpy as np
import recency
from credit_scenarios.models.curves import hazards_to_curves

def exact(h):
    x=np.asarray(h,dtype=np.float64)
    total=x.sum(axis=2,keepdims=True)
    if not np.isfinite(x).all() or (x<0).any() or np.max(np.abs(total-1.0))>2e-6:
        raise ValueError('Monthly probabilities are not valid before numerical normalization')
    return hazards_to_curves(x/total)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--year',required=True,type=int,choices=recency.YEARS)
    p.add_argument('--archive',required=True,type=Path)
    a=p.parse_args()
    # Float32 softmax residuals can otherwise accumulate across 36 months.
    # No model weights, cutoffs, or metrics change; apply the same guard to both models.
    recency.hazards_to_curves=exact
    old=recency.HERE/f'eval_{a.year}'
    if (old/'analysis_receipt.json').is_file():
        receipt=json.loads((old/'analysis_receipt.json').read_text())
        if receipt.get('float64_normalized_monthly_probabilities') is True:
            print('Already verified float64 run',a.year,flush=True)
            raise SystemExit(0)
        old.rename(recency.HERE/f'eval_original_precision_{a.year}')
    recency.score(a.year,a.archive)
    f=old/'analysis_receipt.json';receipt=json.loads(f.read_text())
    receipt['float64_normalized_monthly_probabilities']=True
    receipt['normalization_runner_sha256']=recency.fd(Path(__file__))
    recency.dump(f,receipt)

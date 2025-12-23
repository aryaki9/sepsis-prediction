# synthetic/synthetic_data.py
import numpy as np
import pandas as pd
from pathlib import Path

FEATURES = ['hr','mean_arterial_pressure','platelet','bilirubin','lactate','rr','temp','spo2']

def generate(n_patients=50, hours=200, out='data/raw'):
    rows = []
    for pid in range(n_patients):
        t0 = pd.date_range('2020-01-01', periods=hours, freq='H')
        baseline = np.random.normal(0,1,len(FEATURES))
        for i, t in enumerate(t0):
            vals = baseline + np.random.normal(0,0.5,len(FEATURES)) + 0.02*i
            label = 0
            # inject sepsis-like pattern near the end for some patients
            if i > hours - 30 and np.random.rand() < 0.2:
                vals[0] += 20  # hr up
                vals[1] -= 15  # map down
                vals[4] += 3   # lactate up
                label = 1 if i > hours - 6 else 0
            row = dict(patient_id=int(pid), charttime=t)
            for j, f in enumerate(FEATURES):
                row[f] = float(vals[j])
            row['sepsis_label'] = int(label)
            rows.append(row)
    df = pd.DataFrame(rows)
    Path(out).mkdir(parents=True, exist_ok=True)
    df.to_csv(Path(out)/'synthetic.csv', index=False)
    print('Saved synthetic to', out)

if __name__ == '__main__':
    generate()

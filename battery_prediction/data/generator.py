"""Reproducible, simplified single-cell discharge telemetry."""
from pathlib import Path
import numpy as np
import pandas as pd

LOADS = {'idle': .10, 'light': .35, 'medium': .90, 'heavy': 1.8}

def generate(n=2000, out='data/telemetry.csv', seed=42):
    if n < 1:
        raise ValueError('n must be positive')
    rng = np.random.default_rng(seed)
    rows = []
    cycle = 0
    while len(rows) < n:
        capacity_mah = 3000.0
        remaining = capacity_mah * rng.uniform(.25, 1)
        temperature = rng.uniform(15, 35)
        load = str(rng.choice(list(LOADS)))
        for _ in range(60):
            if len(rows) >= n or remaining <= 0:
                break
            if rng.random() < .15:
                load = str(rng.choice(list(LOADS)))
            current = float(np.clip(rng.normal(LOADS[load], LOADS[load]*.15), .03, 3))
            soc = remaining / capacity_mah
            voltage = float(np.clip(3.0 + 1.2*soc - .045*current + rng.normal(0,.012), 3.0,4.3))
            temperature = float(np.clip(temperature + .035*current**2 - .03*(temperature-25) + rng.normal(0,.15), -10,80))
            runtime = remaining / (current*1000) * 60
            rows.append(dict(cycle_id=cycle, voltage=voltage, current=current,
                             temperature=temperature, load_state=load, soc=soc,
                             capacity_mah=capacity_mah,
                             power=max(0., voltage*current+rng.normal(0,.025)),
                             minutes_left=runtime))
            remaining = max(0., remaining-current*1000/60)
        cycle += 1
    df = pd.DataFrame(rows)
    df['timestamp'] = pd.date_range('2025-01-01', periods=n, freq='min', tz='UTC')
    if out is not None:
        path = Path(out); path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
    return df

"""Summarize archived per-object scores for the equivalent 250-byte program."""
import json
from pathlib import Path
import numpy as np

scores = json.loads(Path(__file__).with_name('scores.json').read_text())['discovered.py']
metrics = np.concatenate(list(scores.values()), axis=-1)
print(metrics.shape[-1], 'objects,', metrics.shape[1], 'masks per object')
for name, values in zip(('Whole IoU', 'Hidden IoU', 'Same-category swap'), metrics):
    print(name, f'{values.mean():.2%}')

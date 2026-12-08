import torch
from pathlib import Path

root = Path(
    '/home/anne/scripts/IEEE_revisions/fgsm_new/surrogate_models'
)

configs = [
    'undefended',
    'defended_30',
    'defended_60',
    'defended_haar',
    'defended_db2'
]

X_ref = torch.load(
    root / 'undefended/results_fcn/X_test_fcn.pt',
    map_location='cpu'
)

for config in configs:
    for surrogate in ['fcn', 'lstm']:

        X = torch.load(
            root / config / f'results_{surrogate}'
            / f'X_test_{surrogate}.pt',
            map_location='cpu'
        )

        print(config, surrogate, torch.equal(X_ref, X))
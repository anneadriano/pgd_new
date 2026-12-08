import torch
from pathlib import Path

root = Path('/home/anne/scripts/IEEE_revisions')

configs = [
    'undefended',
    'defended_30',
    'defended_60',
    'defended_haar',
    'defended_db2'
]

surrogates = ['fcn', 'lstm']
attacks = ['fgsm', 'pgd']

for config in configs:
    print(f'\n--- {config.upper()} ---')

    for surrogate in surrogates:

        original_path = (
            root / 'fgsm_new' / 'surrogate_models'
            / config / f'results_{surrogate}'
            / f'X_test_{surrogate}.pt'
        )

        X_original = torch.load(
            original_path, map_location='cpu'
        ).float()

        for attack in attacks:

            adv_path = (
                root / f'{attack}_new' / 'adv_sample_gen'
                / config / f'results_{surrogate}'
                / f'adv_samples0_{surrogate}.pt'
            )

            if not adv_path.exists():
                print(f'{attack.upper()} {surrogate.upper()}: MISSING')
                continue

            X_adv = torch.load(
                adv_path, map_location='cpu'
            )

            if torch.equal(X_original, X_adv):
                status = 'PASS'
            else:
                status = 'FAIL'

            print(f'{attack.upper()} {surrogate.upper()}: {status}')
            
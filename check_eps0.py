import torch
from pathlib import Path

root = Path('/home/anne/scripts/IEEE_revisions')

# Change this to the configuration you are investigating
config = 'defended_60'

surrogate_dir = root / 'fgsm_new' / 'surrogate_models' / config
adv_dir = root / 'pgd_new' / 'adv_sample_gen' / config

X_fcn = torch.load(
    surrogate_dir / 'results_fcn/X_test_fcn.pt',
    map_location='cpu'
)

X_lstm = torch.load(
    surrogate_dir / 'results_lstm/X_test_lstm.pt',
    map_location='cpu'
)

X_adv_fcn = torch.load(
    adv_dir / 'results_fcn/adv_samples0_fcn.pt',
    map_location='cpu'
)

X_adv_lstm = torch.load(
    adv_dir / 'results_lstm/adv_samples0_lstm.pt',
    map_location='cpu'
)

def compare(name, a, b):
    print(f'\n{name}')
    print('Shape A:', a.shape)
    print('Shape B:', b.shape)

    if a.shape != b.shape:
        print('SHAPE MISMATCH')
        return

    print('Exactly identical:', torch.equal(a, b))
    print('Approximately identical:', torch.allclose(a, b))
    print('Max difference:', (a - b).abs().max().item())


compare('Original FCN vs Original LSTM',
        X_fcn, X_lstm)

compare('Original FCN vs PGD FCN eps=0',
        X_fcn, X_adv_fcn)

compare('Original LSTM vs PGD LSTM eps=0',
        X_lstm, X_adv_lstm)

compare('PGD FCN vs PGD LSTM eps=0',
        X_adv_fcn, X_adv_lstm)


# root = Path('/home/anne/scripts/IEEE_revisions/pgd_new/adv_sample_gen')

# X_undef_fcn = torch.load(
#     root / 'undefended/results_fcn/adv_samples0_fcn.pt',
#     map_location='cpu'
# )

# X_def30_fcn = torch.load(
#     root / 'defended_30/results_fcn/adv_samples0_fcn.pt',
#     map_location='cpu'
# )

# X_def30_lstm = torch.load(
#     root / 'defended_30/results_lstm/adv_samples0_lstm.pt',
#     map_location='cpu'
# )

# compare('Undefended FCN vs MAF30 FCN',
#         X_undef_fcn, X_def30_fcn)

# compare('Undefended FCN vs MAF30 LSTM',
#         X_undef_fcn, X_def30_lstm)
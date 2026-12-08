'''
Plots the target model accuracies against the adversarial epsilon values.
'''
import matplotlib.pyplot as plt
import numpy as np
import ast


defense = 'undefended'  # Change this to the desired defense type

save_path = f'/home/anne/scripts/IEEE_revisions/pgd_new/adv_testing/plots/compare_{defense}.png'
filepath_FCN = f'/home/anne/scripts/IEEE_revisions/pgd_new/adv_testing/FCN/{defense}/calc_best_eps.log'
filepath_LSTM = f'/home/anne/scripts/IEEE_revisions/pgd_new/adv_testing/LSTM/{defense}/calc_best_eps.log'

epsilons = np.arange(0.0, 0.11, 0.01)

# print(epsilons)

with open(filepath_FCN, 'r') as file:
    lines = file.readlines()
    last_line_FCN = lines[-1].strip()

with open(filepath_LSTM, 'r') as file:
    lines = file.readlines()
    last_line_LSTM = lines[-1].strip()

eps_fcn = last_line_FCN.split(':', 1)[1].strip()
eps_fcn = ast.literal_eval(eps_fcn)

eps_lstm = last_line_LSTM.split(':', 1)[1].strip()
eps_lstm = ast.literal_eval(eps_lstm)

if defense == 'defended_30':
    defense_name = 'MAF-30 Defense'
elif defense == 'defended_60':
    defense_name = 'MAF-60 Defense'
elif defense == 'defended_db2':
    defense_name = 'WF-DB2 Defense'
elif defense == 'defended_haar':
    defense_name = 'WF-Haar Defense'
else:
    defense_name = 'No Defense'

print(type(eps_fcn))
print(type(eps_lstm))
# Plotting the results
plt.figure(figsize=(7, 5))
plt.plot(epsilons, eps_fcn, label='FCN Surrogate', marker='o', color='#4A90E2')
plt.plot(epsilons, eps_lstm, label='LSTM Surrogate', marker='o', color='#F5A623')
plt.title(f'Target Model Performance Against PGD Attack \nvs. Perturbation Strength ({defense_name})')
plt.xlabel('Perturbation Strength')
plt.ylabel('Target Model Accuracy (%)')
plt.xticks(np.arange(0.0, 0.1, 0.01))
plt.yticks(np.arange(0, 101, 10))
plt.grid()
plt.legend()
plt.tight_layout()
plt.savefig(save_path, dpi=400)


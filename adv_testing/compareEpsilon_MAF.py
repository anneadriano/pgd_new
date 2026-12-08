'''
Plots the target model accuracies against the adversarial epsilon values.
'''
import matplotlib.pyplot as plt
import numpy as np
import ast

save_path = f'/home/anne/scripts/IEEE_revisions/pgd_new/adv_testing/plots/compareAccs_MAF.png'
epsilons = np.arange(0.0, 0.11, 0.01)


defense = 'defended_30'  # Change this to the desired defense type

fp_FCN_30 = f'/home/anne/scripts/IEEE_revisions/pgd_new/adv_testing/FCN/{defense}/calc_best_eps.log'
fp_LSTM_30 = f'/home/anne/scripts/IEEE_revisions/pgd_new/adv_testing/LSTM/{defense}/calc_best_eps.log'

defense = 'defended_60'  # Change this to the desired defense type

fp_FCN_60 = f'/home/anne/scripts/IEEE_revisions/pgd_new/adv_testing/FCN/{defense}/calc_best_eps.log'
fp_LSTM_60 = f'/home/anne/scripts/IEEE_revisions/pgd_new/adv_testing/LSTM/{defense}/calc_best_eps.log'

paths = [fp_FCN_30, fp_FCN_60, fp_LSTM_30, fp_LSTM_60]

data_list = []
for path in paths:
    with open(path, 'r') as file:
        lines = file.readlines()
        last_line_FCN = lines[-1].strip()
        data = last_line_FCN.split(':', 1)[1].strip()
        data = ast.literal_eval(data)
        data_list.append(np.array(data))

plt.figure(figsize=(8, 5))

plot_labels = ['FCN - MAF_30', 'FCN - MAF_60', 'LSTM - MAF_30', 'LSTM - MAF_60']
# plot_labels = ['FCN - WF-db2', 'FCN - WF-haar', 'LSTM - WF-db2', 'LSTM - WF-haar']

plot_dict = {
    'FCN - MAF_30': {'data': data_list[0], 'color': '#4A90E2'},
    'FCN - MAF_60': {'data': data_list[1], 'color': '#065892'},
    'LSTM - MAF_30': {'data': data_list[2], 'color': '#F5A623'},
    'LSTM - MAF_60': {'data': data_list[3], 'color': '#C47A02'},
}

for label in plot_labels:
    entry = plot_dict[label]
    plt.plot(epsilons, entry['data'], marker='o', label=label, color=entry['color'])

plt.title(f'Target Model Performance Against PGD Attack \n vs. Perturbation Strength (MAF Defenses)')
plt.xlabel("Perturbation Strength")
plt.ylabel("Accuracy (%)")
plt.yticks(np.arange(0, 101, 10))
plt.xticks(epsilons, [f"{eps:.2f}" for eps in epsilons])
plt.legend(loc='lower left')
plt.grid(True)
plt.tight_layout()
plt.savefig(save_path, dpi=400)
plt.close()


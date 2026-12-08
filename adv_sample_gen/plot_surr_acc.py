'''
plots surrogate model accuracy against epsilon
'''
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def plot_accs(epsilons, plot_data, plot_type, save_file):
    plt.figure(figsize=(8, 5))
    
    if plot_type == 'Undef':
        plot_labels = ['FCN Surrogate', 'LSTM Surrogate']
        plot_type = 'Undefended'
        plot_dict = {
            'FCN Surrogate': {'data': plot_data[0], 'color': '#4A90E2'},
            'LSTM Surrogate': {'data': plot_data[1], 'color': '#F5A623'}
        }
    elif plot_type == 'MAF':
        plot_labels = ['FCN - MAF_30', 'FCN - MAF_60', 'LSTM - MAF_30', 'LSTM - MAF_60']
        plot_dict = {
            'FCN - MAF_30': {'data': plot_data[0], 'color': '#4A90E2'},
            'FCN - MAF_60': {'data': plot_data[1], 'color': '#065892'},
            'LSTM - MAF_30': {'data': plot_data[2], 'color': '#F5A623'},
            'LSTM - MAF_60': {'data': plot_data[3], 'color': '#C47A02'},
        }
    else:
        plot_labels = ['FCN - WF-db2', 'FCN - WF-haar', 'LSTM - WF-db2', 'LSTM - WF-haar']
        plot_dict = {
            'FCN - WF-db2': {'data': plot_data[0], 'color': '#4A90E2'},
            'FCN - WF-haar': {'data': plot_data[1], 'color': '#065892'},
            'LSTM - WF-db2': {'data': plot_data[2], 'color': '#F5A623'},
            'LSTM - WF-haar': {'data': plot_data[3], 'color': '#C47A02'},
        }

    # Plotting
    for label in plot_labels:
        entry = plot_dict[label]
        plt.plot(epsilons, entry['data'], marker='o', label=label, color=entry['color'])

    plt.title(f'PGD Performance on Surrogates ({plot_type} Models)')
    plt.xlabel("Perturbation Strength")
    plt.ylabel("Accuracy (%)")
    plt.ylim(0, 100)
    plt.yticks(np.arange(0, 101, 10))
    plt.xticks(epsilons, [f"{eps:.2f}" for eps in epsilons])
    plt.legend(loc='lower left')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_file, dpi=400)
    plt.close()

    return

epsilons = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1]

model_def = 'WF' # 'Undef.', 'MAF', 'WF'
save_file = f'/home/anne/scripts/IEEE_revisions/pgd_new/figures/surr_acc_plots/surrAccs_{model_def}.png'

if model_def == 'Undef':
    fcn_accs = np.array([75.07, 63.06, 47.23, 38.42, 34.84, 32.77, 31.65, 30.88, 30.46, 29.84, 29.64])
    lstm_accs = np.array([75.07, 69.24, 59.57, 52.5, 47.91, 44.72, 42.41, 40.61, 39.16, 37.92, 37.27])

    accs = [fcn_accs, lstm_accs]


else:
    if model_def == 'MAF':
        fcn_accs_30 = np.array([76.01, 71.19, 65.84, 60.07, 56.88, 54.81, 53.21, 51.11, 49.45, 48.18, 47.0])
        fcn_accs_60 = np.array([78.65, 75.01, 69.39, 64.51, 62.26, 60.19, 58.89, 57.05, 55.81, 54.6, 53.8])
        lstm_accs_30 = np.array([76.01, 73.0, 68.62, 62.79, 57.88, 54.54, 52.17, 50.61, 49.42, 48.51, 48.15])
        lstm_accs_60 = np.array([78.65, 74.89, 68.23, 62.88, 58.68, 55.28, 52.03, 49.51, 47.59, 46.29, 45.19]
)

        accs = [fcn_accs_30, fcn_accs_60, lstm_accs_30, lstm_accs_60]

    elif model_def == 'WF':
        fcn_accs_db2 = np.array([73.59, 66.08, 54.6, 47.59, 44.1, 42.35, 41.41, 40.67, 39.75, 38.98, 38.27])
        fcn_accs_haar = np.array([74.42, 74.03, 74.09, 74.24, 73.77, 73.38, 73.11, 72.97, 72.55, 72.38, 72.05])
        lstm_accs_db2 = np.array([73.59, 70.42, 61.58, 54.45, 49.75, 46.5, 45.16, 44.34, 43.36, 42.77, 42.06])
        lstm_accs_haar = np.array([74.42, 74.12, 73.35, 73.35, 72.35, 72.08, 71.16, 70.33, 69.33, 68.12, 67.32]
)

        accs = [fcn_accs_db2, fcn_accs_haar, lstm_accs_db2, lstm_accs_haar]

plot_accs(epsilons, accs, model_def, save_file)
        



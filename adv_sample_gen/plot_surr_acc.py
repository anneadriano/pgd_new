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
        plt.plot(epsilons, entry['data'] * 100, marker='o', label=label, color=entry['color'])

    plt.title(f'PGD Performance on Surrogates ({plot_type} Models)')
    plt.xlabel("Perturbation Strength")
    plt.ylabel("Accuracy (%)")
    plt.yticks(np.arange(0, 101, 10))
    plt.xticks(epsilons, [f"{eps:.2f}" for eps in epsilons])
    plt.legend(loc='lower left')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_file, dpi=400)
    plt.close()

    return

epsilons = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1]

model_def = 'Undef' # 'Undef.', 'MAF', 'WF'
save_file = f'/home/anne/scripts/pgd/figures/surr_acc_plots/surrAccs_{model_def}.png'

if model_def == 'Undef':
    fcn_accs = np.array([0.92, 0.57, 0.4, 0.36, 0.31, 0.28, 0.24, 0.21, 0.19, 0.18, 0.17])
    lstm_accs = np.array([0.81, 0.67, 0.55, 0.45, 0.4, 0.36, 0.33, 0.31, 0.3, 0.28, 0.26])

    accs = [fcn_accs, lstm_accs]


else:
    if model_def == 'MAF':
        fcn_accs_30 = np.array([0.87, 0.56, 0.34, 0.27, 0.23, 0.21, 0.2, 0.19, 0.18, 0.17, 0.17])
        fcn_accs_60 = np.array([0.84, 0.64, 0.4, 0.26, 0.19, 0.17, 0.16, 0.15, 0.14, 0.14, 0.13])
        lstm_accs_30 = np.array([0.77, 0.75, 0.73, 0.7, 0.67, 0.66, 0.63, 0.61, 0.6, 0.58, 0.55])
        lstm_accs_60 = np.array([0.85, 0.83, 0.78, 0.73, 0.69, 0.64, 0.59, 0.54, 0.51, 0.47, 0.42])

        accs = [fcn_accs_30, fcn_accs_60, lstm_accs_30, lstm_accs_60]

    elif model_def == 'WF':
        fcn_accs_db2 = np.array([0.88, 0.6, 0.42, 0.35, 0.31, 0.28, 0.26, 0.25, 0.24, 0.22, 0.22])
        fcn_accs_haar = np.array([0.89, 0.59, 0.38, 0.32, 0.28, 0.25, 0.24, 0.22, 0.21, 0.21, 0.2])
        lstm_accs_db2 = np.array([0.75, 0.69, 0.64, 0.59, 0.54, 0.5, 0.47, 0.42, 0.42, 0.39, 0.36])
        lstm_accs_haar = np.array([0.76, 0.73, 0.68, 0.64, 0.63, 0.59, 0.56, 0.52, 0.51, 0.48, 0.45])

        accs = [fcn_accs_db2, fcn_accs_haar, lstm_accs_db2, lstm_accs_haar]

plot_accs(epsilons, accs, model_def, save_file)
        



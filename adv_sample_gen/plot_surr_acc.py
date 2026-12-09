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

model_def = 'MAF' # 'Undef', 'MAF', 'WF'

save_file = f'/home/anne/scripts/IEEE_revisions/pgd_new/figures/surr_acc_plots/surrAccs_{model_def}.png'

if model_def == 'Undef':

    fcn_accs = np.array([0.94, 0.49, 0.23, 0.14, 0.11, 0.09, 0.08, 0.07, 0.06, 0.06, 0.05]) * 100
    lstm_accs = np.array([0.9198, 0.6102, 0.4451, 0.3975, 0.37, 0.3531, 0.336, 0.315, 0.2943, 0.2718, 0.2567]) * 100

    accs = [fcn_accs, lstm_accs]

elif model_def == 'MAF':

    fcn_accs_30 = np.array([0.87, 0.46, 0.23, 0.15, 0.11, 0.09, 0.07, 0.06, 0.06, 0.05, 0.04]) * 100
    fcn_accs_60 = np.array([0.85, 0.45, 0.22, 0.14, 0.11, 0.09, 0.07, 0.06, 0.05, 0.05, 0.04]) * 100
    lstm_accs_30 = np.array([0.8867, 0.7687, 0.6324, 0.5067, 0.4161, 0.3715, 0.3372, 0.3147, 0.2904, 0.2742, 0.2582]) * 100
    lstm_accs_60 = np.array([0.9417, 0.727, 0.5602, 0.472, 0.4111, 0.3641, 0.3292, 0.2961, 0.2659, 0.2428, 0.2236]) * 100

    accs = [fcn_accs_30, fcn_accs_60, lstm_accs_30, lstm_accs_60]

elif model_def == 'WF':

    fcn_accs_db2 = np.array([0.9, 0.52, 0.3, 0.23, 0.18, 0.15, 0.13, 0.11, 0.1, 0.09, 0.08]) * 100
    fcn_accs_haar = np.array([0.66, 0.65, 0.65, 0.64, 0.63, 0.62, 0.61, 0.61, 0.6, 0.59, 0.59]) * 100
    lstm_accs_db2 = np.array([0.9, 0.5626, 0.3608, 0.2946, 0.2511, 0.2144, 0.1925, 0.173, 0.1591, 0.1473, 0.1381]) * 100
    lstm_accs_haar = np.array([0.7995, 0.7844, 0.7631, 0.7359, 0.706, 0.661, 0.6208, 0.5836, 0.5466, 0.5161, 0.4848]) * 100

    accs = [fcn_accs_db2, fcn_accs_haar, lstm_accs_db2, lstm_accs_haar]

plot_accs(epsilons, accs, model_def, save_file)
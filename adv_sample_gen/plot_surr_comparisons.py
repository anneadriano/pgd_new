'''
Compare performance of samples across surrogate models 
plots classification differences (rtw - wtr)
specify defense type
'''

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def plot_data(epsilons, plot_data, plot_type, save_file):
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

    plt.title(f'PGD Net Attack Effectiveness: {plot_type} Surrogate Models')
    plt.xlabel("Perturbation Strength")
    plt.ylabel("% Net Effectiveness")
    plt.yticks(np.arange(0, 101, 10))
    plt.xticks(epsilons, [f"{eps:.2f}" for eps in epsilons])
    plt.legend(loc='lower right')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_file, dpi=400)
    plt.close()

    return

epsilons = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1]

model_def = 'WF' # 'Undef.', 'MAF', 'WF'
save_file = f'/home/anne/scripts/pgd/figures/misclass_plots_surr/surrComparison_{model_def}.png'

if model_def == 'Undef':
    fcn_rtw = np.array([1204, 1758, 1898, 2060, 2180, 2310, 2400, 2466, 2510, 2544])  #right to wrong
    fcn_wtr = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0]) # wrong to right
    lstm_rtw = np.array([697, 1048, 1338, 1514, 1628, 1711, 1788, 1825, 1856, 1929])
    lstm_wtr = np.array([243, 183, 142, 124, 105, 103, 96, 109, 75, 90])

    fcn_diff = (fcn_rtw - fcn_wtr) / (fcn_rtw + fcn_wtr) * 100
    lstm_diff = (lstm_rtw - lstm_wtr) / (lstm_rtw + lstm_wtr) * 100
    data = [fcn_diff, lstm_diff]

else:
    if model_def == 'MAF':
        fcn_maf30_rtw = np.array([1045, 1765, 2027, 2142, 2203, 2240, 2282, 2319, 2350, 2363])
        fcn_maf30_wtr = np.array([0, 0, 2, 2, 2, 2, 2, 2, 2, 2])
        lstm_maf30_rtw = np.array([408, 456, 542, 630, 657, 751, 794, 829, 889, 972])
        lstm_maf30_wtr = np.array([335, 344, 322, 311, 300, 295, 260, 268, 246, 247])
        fcn_maf60_rtw = np.array([688, 1499, 1972, 2177, 2254, 2305, 2329, 2355, 2372, 2386])
        fcn_maf60_wtr = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        lstm_maf60_rtw = np.array([334, 478, 608, 738, 885, 1037, 1183, 1270, 1406, 1553])
        lstm_maf60_wtr = np.array([245, 240, 202, 179, 157, 141, 127, 123, 109, 96])

        fcn_diff1 = (fcn_maf30_rtw - fcn_maf30_wtr) / (fcn_maf30_rtw + fcn_maf30_wtr) * 100
        lstm_diff1 = (lstm_maf30_rtw - lstm_maf30_wtr) / (lstm_maf30_rtw + lstm_maf30_wtr) * 100
        fcn_diff2 = (fcn_maf60_rtw - fcn_maf60_wtr) / (fcn_maf60_rtw + fcn_maf60_wtr) * 100
        lstm_diff2 = (lstm_maf60_rtw - lstm_maf60_wtr) / (lstm_maf60_rtw + lstm_maf60_wtr) * 100

    elif model_def == 'WF':
        fcn_WFdb2_rtw = np.array([940, 1538, 1759, 1897, 2001, 2072, 2123, 2160, 2201, 2225])
        fcn_WFdb2_wtr = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        lstm_WFdb2_rtw = np.array([507, 648, 790, 958, 1085, 1158, 1269, 1301, 1390, 1473])
        lstm_WFdb2_wtr = np.array([329, 295, 270, 266, 252, 226, 180, 207, 186, 173])
        fcn_WFhaar_rtw = np.array([1028, 1727, 1935, 2055, 2157, 2211, 2262, 2286, 2310, 2326])
        fcn_WFhaar_wtr = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        lstm_WFhaar_rtw = np.array([463, 589, 711, 765, 853, 950, 1030, 1107, 1157, 1271])
        lstm_WFhaar_wtr = np.array([348, 332, 315, 314, 261, 264, 230, 251, 222, 226])

        fcn_diff1 = (fcn_WFdb2_rtw - fcn_WFdb2_wtr) / (fcn_WFdb2_rtw + fcn_WFdb2_wtr) * 100
        lstm_diff1 = (lstm_WFdb2_rtw - lstm_WFdb2_wtr) / (lstm_WFdb2_rtw + lstm_WFdb2_wtr) * 100
        fcn_diff2 = (fcn_WFhaar_rtw - fcn_WFhaar_wtr) / (fcn_WFhaar_rtw + fcn_WFhaar_wtr) * 100
        lstm_diff2 = (lstm_WFhaar_rtw - lstm_WFhaar_wtr) / (lstm_WFhaar_rtw + lstm_WFhaar_wtr) * 100
    
    data = [fcn_diff1, fcn_diff2, lstm_diff1, lstm_diff2]


plot_data(epsilons, data, model_def, save_file)



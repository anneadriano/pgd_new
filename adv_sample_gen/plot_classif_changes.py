'''
Plots number of samples that were initially classified correctly and then misclassified after perturbation
OR
Plots number of samples that were initially misclassified and then classified correctly after perturbation
Specify surrogate model
'''

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def plot_data(epsilons, plot_data, plot_type, save_file, surrogate):
    plt.figure(figsize=(8, 5))
    
    plot_labels = ['Undefended', 'MAF_30', 'MAF_60', 'WF_db2', 'WF_haar']

    if plot_type == 'classificationDifference':
        plt.title(f"PGD Net Attack Effectiveness (Instances): {surrogate} Surrogate")
        if surrogate.upper() == 'LSTM':
            colors = {
                'Undefended': '#ff7f0e',     # orange
                'MAF_30': '#d62728',         # red
                'MAF_60': '#b2182b',         # darker red
                'WF_db2': '#fdbf11',         # mustard yellow
                'WF_haar': '#e6ac00'         # darker mustard
            }
        elif surrogate.upper() == 'FCN':
            colors = {
                'Undefended': '#1f77b4',     # blue
                'MAF_30': '#2ca02c',         # green
                'MAF_60': '#006400',         # dark green
                'WF_db2': '#9467bd',         # purple
                'WF_haar': '#6a3d9a'         # dark purple
            }
        else:
            # fallback to gray if unknown surrogate
            colors = {label: '#7f7f7f' for label in plot_labels}

        for data, label in zip(plot_data, plot_labels):
            plt.plot(epsilons, data, marker='o', label=label, color=colors[label])

        plt.title(f"PGD Net Attack Effectiveness (Instances): {surrogate} Surrogate")
        plt.xlabel("Perturbation Strength")
        plt.ylabel("Number of Samples")
        plt.yticks(np.arange(0, 2600, 250))
        plt.xticks(epsilons, [f"{eps:.2f}" for eps in epsilons])
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(save_file, dpi=400)
        plt.close()

    else: 
        plt.title(f"PGD Prediction Changes Based on {surrogate} Gradients: " + ("Right to Wrong" if "rightToWrong" in save_file else "Wrong to Right"))

        for data, label in zip(plot_data, plot_labels):
            plt.plot(epsilons, data, marker='o', label=label)

        plt.xlabel("Perturbation Strength")
        plt.ylabel("Number of Samples")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(save_file, dpi=400)
        plt.close()

    return


epsilons = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1]

surrogate = 'FCN'
plot_type = 'classificationDifference'  # 'wrongToRight' or 'rightToWrong' or 'classificationDifference'

if surrogate == 'FCN':
    undefended_rtw = [1204, 1758, 1898, 2060, 2180, 2310, 2400, 2466, 2510, 2544]  #right to wrong
    undefended_wtr = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0] # wrong to right
    defended_30_rtw = [1045, 1765, 2027, 2142, 2203, 2240, 2282, 2319, 2350, 2363]
    defended_30_wtr = [0, 0, 2, 2, 2, 2, 2, 2, 2, 2]
    defended_60_rtw = [688, 1499, 1972, 2177, 2254, 2305, 2329, 2355, 2372, 2386]
    defended_60_wtr = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    defended_db2_rtw = [940, 1538, 1759, 1897, 2001, 2072, 2123, 2160, 2201, 2225]
    defended_db2_wtr = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    defended_haar_rtw = [1028, 1727, 1935, 2055, 2157, 2211, 2262, 2286, 2310, 2326]
    defended_haar_wtr = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
else:
    undefended_rtw = [697, 1048, 1338, 1514, 1628, 1711, 1788, 1825, 1856, 1929]
    undefended_wtr = [243, 183, 142, 124, 105, 103, 96, 109, 75, 90]
    defended_30_rtw = [408, 456, 542, 630, 657, 751, 794, 829, 889, 972]
    defended_30_wtr = [335, 344, 322, 311, 300, 295, 260, 268, 246, 247]
    defended_60_rtw = [334, 478, 608, 738, 885, 1037, 1183, 1270, 1406, 1553]
    defended_60_wtr = [245, 240, 202, 179, 157, 141, 127, 123, 109, 96]
    defended_db2_rtw = [507, 648, 790, 958, 1085, 1158, 1269, 1301, 1390, 1473]
    defended_db2_wtr = [329, 295, 270, 266, 252, 226, 180, 207, 186, 173]
    defended_haar_rtw = [463, 589, 711, 765, 853, 950, 1030, 1107, 1157, 1271]
    defended_haar_wtr = [348, 332, 315, 314, 261, 264, 230, 251, 222, 226]




if plot_type == 'wrongToRight':
    save_file = f'/home/anne/scripts/pgd/figures/misclass_plots_surr/wrongToRight_{surrogate}.png'
    plot_labels = ['Undefended', 'MAF (win=30)', 'MAF (win=60)', 'WF (db2)', 'WF (haar)']

elif plot_type == 'rightToWrong':
    save_file = f'/home/anne/scripts/pgd/figures/misclass_plots_surr/rightToWrong_{surrogate}.png'
   
else:
    save_file = f'/home/anne/scripts/pgd/figures/misclass_plots_surr/classifDiff_{surrogate}.png'

    for i in range(len(undefended_rtw)):
        undefended_diff = np.array(undefended_rtw) - np.array(undefended_wtr)
        defended_30_diff = np.array(defended_30_rtw) - np.array(defended_30_wtr)
        defended_60_diff = np.array(defended_60_rtw) - np.array(defended_60_wtr)
        defended_db2_diff = np.array(defended_db2_rtw) - np.array(defended_db2_wtr)
        defended_haar_diff = np.array(defended_haar_rtw) - np.array(defended_haar_wtr)


    data = [undefended_diff, defended_30_diff, defended_60_diff, defended_db2_diff, defended_haar_diff]

plot_data(epsilons, data, plot_type, save_file, surrogate)



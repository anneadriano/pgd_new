'''
Plots adversarial samples against original samples
'''

import torch
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import sys

def plot_samples(samples, save_loc, idx, epsilons, model):
    if model == 'fcn':
        mod = 'FCN'
    elif model == 'lstm':
        mod = 'LSTM'

    t = np.arange(0, 1200) * 0.1
    
    # First color green, then warm colors from 'YlOrRd' palette
    palette = sns.color_palette("YlOrRd", samples.shape[0])
    colors = ['green'] + palette[1:]
    
    for i in range(samples.shape[0]):
        plt.plot(t[150:200], samples[i, 150:200], color=colors[i], label=f"ε = {epsilons[i].round(4)} / 25")

    plt.legend(fontsize='small')
    plt.title(f"Light curve with varying PGD-{mod} perturbation strength (ε)")
    plt.xlabel("Time [s]")
    plt.ylabel('Apparent Magnitude (z-Normalized)')

    plt.savefig(save_loc + f'LC_idx{idx}_{model}.png', dpi=400)

    return

model = 'lstm'
model_type = 'undefended'
window_size = 30

if model_type == 'defended':
    plot_location = f'/home/anne/scripts/pgd/adv_sample_gen/plots/{model_type}_{window_size}/'
    sample_loc = f'/home/anne/scripts/pgd/adv_sample_gen/{model_type}_{window_size}/results_{model}/'
else: 
    plot_location = f'/home/anne/scripts/pgd/adv_sample_gen/{model_type}'
    sample_loc = f'/home/anne/scripts/pgd/adv_sample_gen/{model_type}/results_{model}/'

plot_location = '/home/anne/scripts/pgd/figures/'

idx = 12
samples_to_plot = []
labels = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1]
labels_idx = list(range(len(labels)))
labels_idx = [0, 1, 5]
epsilons = []

# Find raw sample and calculate min, max, epsilon, step size
raw = torch.load(sample_loc + f'adv_samples0_{model}.pt').detach().numpy()[idx]
print('Raw sample shape: ', raw.shape)
raw_min = np.min(raw)
raw_max = np.max(raw)
raw_range = raw_max - raw_min
print('Raw sample min: ', raw_min)
print('Raw sample max: ', raw_max)
print('Raw sample range: ', raw_range)

# Goes through all epsilon values to collect the samples at index idx
for i, eps in enumerate(labels):

    if i in labels_idx:
        samples = torch.load(sample_loc + f'adv_samples{i}_{model}.pt')
        np_samples = samples.detach().numpy()

        # print(samples.shape)
        # print(samples[idx].shape)
        # print(type(samples[idx]))

        samples_to_plot.append(np_samples[idx])
        epsilon = labels[i] * raw_range
        epsilons.append(epsilon)


samples_to_plot = np.squeeze(np.array(samples_to_plot))
print(samples_to_plot.shape)
print(samples_to_plot[0].shape)

plot_samples(samples_to_plot, plot_location, idx, epsilons, model)


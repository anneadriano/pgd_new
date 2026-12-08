'''
loops through all epsilons to test the performance of the model on PGD-perturbed samples
Determines highest performing epsilon (ie. epsilon value wiht lowest lstmfcn accuracy)


python adv_testing/PL_new.py 2>&1 | tee adv_testing/FCN/defended_db2/calc_best_eps.log


python adv_testing/performance_loop.py  # optional: RUN_ID=run_01 python adv_testing/performance_loop.py

'''


from torch.utils.data import DataLoader, Dataset
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import sys
import os
import csv
from datetime import datetime, timezone
import pywt


np.random.seed(42)
torch.manual_seed(42)

class LSTM_FCN(nn.Module):
    def __init__(self, 
                 input_dim, 
                 lstm_hidden_dim, 
                 num_lstm_layers, 
                 num_classes, 
                 lstm_dropout,
                 bn_momentum):
        
        super(LSTM_FCN, self).__init__()
        
        self.lstm_hidden_dim = lstm_hidden_dim
        self.num_lstm_layers = num_lstm_layers
        self.input_dim = input_dim
        self.momentum = bn_momentum

        # LSTM part
        self.lstm = nn.LSTM(input_dim, lstm_hidden_dim, num_lstm_layers, 
                            batch_first=True, dropout=lstm_dropout if num_lstm_layers > 1 else 0)
        
        # Dropout after LSTM
        self.dropout_lstm_out = nn.Dropout(lstm_dropout)
        
        # Fully Convolutional Network part
        self.conv1 = nn.Conv1d(in_channels=input_dim, out_channels=128, kernel_size=8, padding=3)
        self.conv2 = nn.Conv1d(in_channels=128, out_channels=256, kernel_size=5, padding=2)
        self.conv3 = nn.Conv1d(in_channels=256, out_channels=128, kernel_size=3, padding=1)
        
        # Batch Normalization layers
        self.bn1 = nn.BatchNorm1d(num_features=128, momentum=bn_momentum, eps=1e-3)
        self.bn2 = nn.BatchNorm1d(num_features=256, momentum=bn_momentum, eps=1e-3)
        self.bn3 = nn.BatchNorm1d(num_features=128, momentum=bn_momentum, eps=1e-3)
        
        # Global Average Pooling layer
        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)

        # CNN Dropout
        # self.dropout_cnn = nn.Dropout(cnn_dropout)
        
        self.fc = nn.Linear(lstm_hidden_dim + 128, num_classes)
        
    def forward(self, x):
        cnn_input = x.transpose(1, 2)# Transpose to (batch_size, input_dim/channels, sequence_length)
        lstm_input = x

        # FCN part
        x = F.relu(self.bn1(self.conv1(cnn_input)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))

        x = self.global_avg_pool(x)
        fcn_out = torch.flatten(x, 1)
        # fcn_out = self.dropout_cnn(x)  

        # LSTM part
        h0 = torch.zeros(self.num_lstm_layers, lstm_input.size(0), self.lstm_hidden_dim).to(lstm_input.device)
        c0 = torch.zeros(self.num_lstm_layers, lstm_input.size(0), self.lstm_hidden_dim).to(lstm_input.device)
        lstm_out, _ = self.lstm(lstm_input, (h0, c0))
        lstm_out = self.dropout_lstm_out(lstm_out[:, -1, :])  # Apply dropout to LSTM output
        
        # Concatenate LSTM and FCN outputs
        combined = torch.cat((lstm_out, fcn_out), dim=1)
        
        # Fully connected layer for classification
        out = self.fc(combined)
        
        return out

class CustomDataset(Dataset):
    def __init__(self, X, y):
        """
            X (Tensor): The input features of shape (samples, timesteps, features)
            y (Tensor): The labels or target values of shape (samples,)
        """
        self.X = X
        self.y = y

    def __len__(self):
        """
        Returns the total number of samples in the dataset
        """
        return len(self.X)

    def __getitem__(self, idx):
        """
        Returns a single sample and its corresponding label
        """
        return self.X[idx], self.y[idx]

def set_device():
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if torch.cuda.is_available():
        device = torch.device("cuda")
        print("GPU is available")
    else:
        device = torch.device("cpu")
        print("GPU is not available, using CPU instead")

    return device

def save_confMatrix(matrix, plot_location, title):
    """Save a row-normalized confusion-matrix heatmap and its raw counts as CSV."""
    matrix = np.asarray(matrix)
    row_sums = matrix.sum(axis=1, keepdims=True)
    normalized_matrix = np.divide(
        matrix,
        row_sums,
        out=np.zeros_like(matrix, dtype=float),
        where=row_sums != 0
    )

    os.makedirs(os.path.dirname(plot_location), exist_ok=True)

    plt.figure(figsize=(10, 7))
    sns.heatmap(
        normalized_matrix,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=["INACT", "ACT"],
        yticklabels=["INACT", "ACT"]
    )
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title(title)
    plt.tight_layout()
    plt.savefig(plot_location, dpi=300, bbox_inches='tight')
    plt.close()

    # Preserve the unnormalized integer counts alongside the heatmap.
    csv_location = os.path.splitext(plot_location)[0] + '.csv'
    np.savetxt(csv_location, matrix, delimiter=',', fmt='%d',
               header='Predicted INACT,Predicted ACT',
               comments='')

def bayes_thresh(coeffs, eps=1e-8):
    '''
    Calculates threshold for each subband using Bayesian approach
    '''
    thresholded_coeffs = []
    for j, detail in enumerate(coeffs[1:]):
        sigma = np.median(np.abs(detail)) / 0.6745
        std_detail = np.std(detail)

        if sigma < eps or std_detail < eps:
            threshold = 0.0
        else:
            threshold = sigma**2 / std_detail

        thresholded_detail = pywt.threshold(detail, threshold, mode='hard')
        thresholded_coeffs.append(thresholded_detail)

    return [coeffs[0]] + thresholded_coeffs

def moving_average_filter(data, window_size):
    """
    Applies moving average filtering to the input data tensor of shape [samples, 1200, 1]
    """
    # Make sure data is of shape [batch, channels, time] for conv1d
    x = data.permute(0, 2, 1)  # [samples, 1, 1200]

    # Define averaging kernel
    kernel = torch.ones(1, 1, window_size, device=x.device) / window_size

    # Apply convolution (no padding => valid window)
    filtered = F.conv1d(x, kernel)

    print(f'Original shape: {x.shape}. Filtered shape: {filtered.shape}')
    
    return filtered.permute(0, 2, 1)  # [samples, 1171, 1]

def wavelet_filter(x, wavelet='haar'):
    T = len(x)
    level = int(np.floor(0.5 * np.log2(T)))
    coeffs = pywt.wavedec(x, wavelet=wavelet, level=level)
    coeffs_thresh = bayes_thresh(coeffs)
    x_filtered = pywt.waverec(coeffs_thresh, wavelet=wavelet)
    return x_filtered[:T]

def apply_wavelet_filtering(tensor, wavelet):
    '''
    Applies wavelet filtering to each sample in a 3D PyTorch tensor [N, T, 1]
    '''
    tensor.requires_grad = False

    N, T, C = tensor.shape
    assert C == 1, "Expected univariate time series (last dim = 1)"
    
    tensor_np = tensor.squeeze(-1).cpu().numpy()  # shape: [N, T]
    
    # Apply filtering to each sample
    filtered_np = np.array([wavelet_filter(sample, wavelet) for sample in tensor_np])
    
    # Convert back to torch and reshape to [N, T, 1]
    filtered_tensor = torch.from_numpy(filtered_np).float().unsqueeze(-1)
    
    return filtered_tensor

# --------------------------------------------
batch_size = 64  # Batch size
input_dim = 1  # Number of input features
hidden_dim = 32  # Number of LSTM hidden units
lstm_layers = 6  # Number of LSTM layers
output_dim = 2  # Number of classes
num_epochs = 1000
learning_rate = 0.0001
lstm_dropout = 0.1
bn_momentum = 0.6
# --------------------------------------------

epsilons = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1]

device = set_device()
surrogate = 'lstm'
model = surrogate.upper()
model_type = 'defended'
window_size = 'db2'

ground_truth_labels = '/home/anne/scripts/IEEE_revisions/fgsm_new/surrogate_models/y_test_true.pt'

if model_type == 'undefended':
    lstmfcn_model_path = f'/home/anne/scripts/IEEE_revisions/fgsm_new/target_model/results/lstmfcn.pth' 
    Xtest_path = f'/home/anne/scripts/IEEE_revisions/fgsm_new/surrogate_models/{model_type}/results_{surrogate}/X_test_{surrogate}.pt'
    confMatrix_location= f'/home/anne/scripts/IEEE_revisions/pgd_new/adv_testing/{model}/{model_type}/'
    X_test = torch.load(Xtest_path, map_location='cpu').float()

else:
    Xtest_path = f'/home/anne/scripts/IEEE_revisions/fgsm_new/surrogate_models/{model_type}_{window_size}/results_{surrogate}/X_test_{surrogate}.pt'
    confMatrix_location= f'/home/anne/scripts/IEEE_revisions/pgd_new/adv_testing/{model}/defended_{window_size}/'
    X_test = torch.load(Xtest_path, map_location='cpu').float()

    if window_size != 'db2' and window_size != 'haar':
        X_test = moving_average_filter(X_test, window_size) # Apply moving average filtering to the test data
        lstmfcn_model_path = f'/home/anne/scripts/IEEE_revisions/fgsm_new/defense_methods/results_{window_size}/lstmfcn_maf.pth'
    else:
        X_test = apply_wavelet_filtering(X_test, wavelet=window_size) # Apply wavelet filtering to the test data
        lstmfcn_model_path = f'/home/anne/scripts/IEEE_revisions/fgsm_new/defense_methods/results_{window_size}/lstmfcn_wf.pth'

# Keep each evaluation run separate; override with RUN_ID if desired.
run_id = os.environ.get('RUN_ID') or datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
confMatrix_location = os.path.join(confMatrix_location, run_id) + os.sep
os.makedirs(confMatrix_location, exist_ok=False)
print(f'Run ID: {run_id}; results: {confMatrix_location}')
X_test_raw = torch.load(Xtest_path, map_location='cpu').float()
y_test = torch.load(ground_truth_labels, map_location='cpu').long().reshape(-1)
if len(X_test) != len(y_test):
    raise ValueError('Clean sample count does not match ground truth labels.')
if not torch.isin(y_test, torch.tensor([0, 1])).all():
    raise ValueError('Expected binary ground truth labels.')
np.save(os.path.join(confMatrix_location, 'ground_truth.npy'), y_test.numpy())

test_set = CustomDataset(X_test, y_test)
test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

model = LSTM_FCN(input_dim, 
                hidden_dim, 
                lstm_layers, 
                output_dim, 
                lstm_dropout,
                bn_momentum
                ).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

# Load the best lstmfcn model
model.load_state_dict(torch.load(lstmfcn_model_path, map_location=device))
# Evaluation mode is essential: disables dropout and uses saved BatchNorm statistics.
model.eval()

# Get predictions on og samples
predictions = []
with torch.no_grad():
    for x, _ in test_loader:
        out = model(x.to(device))
        y_hat = torch.argmax(out, dim=1)
        predictions += y_hat.tolist()

# Calculate accuracy
print('\nRESULTS ON ORIGINAL DATA AND GROUND TRUTH LABELS')
test_acc = accuracy_score(y_test, predictions)
print(f"Test Accuracy: {test_acc * 100:.2f}%")

# Calculate F1 score
f1 = f1_score(y_test, predictions, average='weighted')
print(f"F1 Score: {f1:.2f}")

# Calculate confusion matrix
conf_matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
title = 'LSTM-FCN Confusion Matrix on Original Data'
save_confMatrix(conf_matrix, confMatrix_location + 'LSTMFCN_confMatrix_ogData.png', title ) #saves confusion matrix
print("Confusion Matrix:")
print(conf_matrix)

# Get a classification report
class_report = classification_report(
    y_test, predictions, labels=[0, 1], target_names=['INACT', 'ACT'], zero_division=0
)
print("Classification Report:")
print(class_report)

np.save(os.path.join(confMatrix_location, 'clean_predictions.npy'), np.asarray(predictions))
metrics_path = os.path.join(confMatrix_location, 'metrics.csv')
metric_fields = ['condition', 'epsilon', 'accuracy', 'weighted_f1', 'n_samples',
                 'originally_correct', 'correct_to_wrong', 'attack_success_rate', 'changed_predictions']
with open(metrics_path, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(metric_fields)
    writer.writerow(['clean', '', test_acc, f1, len(y_test),
                     int((np.asarray(predictions) == y_test.numpy()).sum()), 0, '', 0])
lowest_acc = float('inf')
accs = []

for eps_index, eps in enumerate(epsilons):

    if model_type == 'undefended':
        Xtest_adv_path = f'/home/anne/scripts/IEEE_revisions/pgd_new/adv_sample_gen/{model_type}/results_{surrogate}/adv_samples{eps_index}_{surrogate}.pt' # this is the data that we are perturbing
        X_test_adv = torch.load(Xtest_adv_path, map_location='cpu').float()
        X_test_adv_eval = X_test_adv

    else:
        Xtest_adv_path = f'/home/anne/scripts/IEEE_revisions/pgd_new/adv_sample_gen/{model_type}_{window_size}/results_{surrogate}/adv_samples{eps_index}_{surrogate}.pt' # this is the data that we are perturbing
        X_test_adv = torch.load(Xtest_adv_path, map_location='cpu').float()
        if window_size != 'db2' and window_size != 'haar':
            X_test_adv_eval = moving_average_filter(X_test_adv, window_size) # Apply moving average filtering to adversarial data
        else:
            X_test_adv_eval = apply_wavelet_filtering(X_test_adv, wavelet=window_size) # Apply wavelet filtering to adversarial data

    # Validate raw samples for all defenses, not only undefended.
    if X_test_adv.shape != X_test_raw.shape:
        raise ValueError(f'Raw adversarial shape mismatch at epsilon={eps}')
    if eps == 0.0 and not torch.equal(X_test_adv, X_test_raw):
        raise ValueError('Epsilon-zero samples differ from clean raw samples; check paths and ordering.')
    if X_test_adv_eval.shape != X_test.shape:
        raise ValueError(f'Evaluation shape mismatch at epsilon={eps}')

    print(f'X_test_adv shape: {X_test_adv.shape}')
    print(f'X_test_adv_eval shape: {X_test_adv_eval.shape}')

    # The adversarial samples must retain the original test-set order and count.
    if len(X_test_adv_eval) != len(y_test):
        raise ValueError(
            f'Adversarial sample count ({len(X_test_adv_eval)}) does not match '
            f'ground-truth label count ({len(y_test)}). Check the attack-generation script.'
        )
    if model_type == 'undefended' and X_test_adv_eval.shape != X_test.shape:
        raise ValueError(
            f'Adversarial shape {tuple(X_test_adv_eval.shape)} does not match original '
            f'test shape {tuple(X_test.shape)}.'
        )

    test_set_adv = CustomDataset(X_test_adv_eval, y_test)
    test_loader_adv = DataLoader(test_set_adv, batch_size=batch_size, shuffle=False)


    # Get predictions on adv samples
    predictions_adv = []
    with torch.no_grad():
        for x, _ in test_loader_adv:
            out = model(x.to(device))
            y_hat = torch.argmax(out, dim=1)
            predictions_adv += y_hat.tolist()

    # Calculate accuracy
    print(f'\nRESULTS ON PERTURBED DATA AND GROUND TRUTH LABELS (eps_pct={eps})')
    adv_test_acc = accuracy_score(y_test, predictions_adv)
    print(f"Test Accuracy: {adv_test_acc * 100:.2f}%")

    # Calculate F1 score
    f1 = f1_score(y_test, predictions_adv, average='weighted')
    print(f"F1 Score: {f1:.2f}")

    # Calculate confusion matrix
    conf_matrix = confusion_matrix(y_test, predictions_adv, labels=[0, 1])
    print("Confusion Matrix:")
    print(conf_matrix)
    

    # Get a classification report
    class_report = classification_report(
        y_test, predictions_adv, labels=[0, 1], target_names=['INACT', 'ACT'], zero_division=0
    )
    print("Classification Report:")
    print(class_report)

    # Compare class-wise outcomes against the unperturbed predictions.
    y_true_cpu = y_test.detach().cpu()
    y_original_cpu = torch.as_tensor(predictions).cpu()
    y_adv_cpu = torch.as_tensor(predictions_adv).cpu()
    for cls, class_name in [(0, 'INACT'), (1, 'ACT')]:
        class_mask = (y_true_cpu == cls)
        original_correct = (y_original_cpu[class_mask] == cls).sum().item()
        adversarial_correct = (y_adv_cpu[class_mask] == cls).sum().item()
        changed_predictions = (y_original_cpu[class_mask] != y_adv_cpu[class_mask]).sum().item()
        class_total = class_mask.sum().item()
        print(
            f'{class_name}: {adversarial_correct}/{class_total} correct after perturbation; '
            f'{original_correct}/{class_total} correct before perturbation; '
            f'{changed_predictions} predictions changed.'
        )

    eps_label = f'{eps:.2f}'.replace('.', 'p')
    np.save(os.path.join(confMatrix_location, f'predictions_eps_{eps_label}.npy'),
            np.asarray(predictions_adv))
    truth = y_test.numpy()
    clean = np.asarray(predictions)
    attacked = np.asarray(predictions_adv)
    originally_correct = clean == truth
    n_correct = int(originally_correct.sum())
    correct_to_wrong = int((originally_correct & (attacked != truth)).sum())
    asr = correct_to_wrong / n_correct if n_correct else float('nan')
    changed = int((clean != attacked).sum())
    with open(metrics_path, 'a', newline='') as f:
        csv.writer(f).writerow(['attacked', eps, adv_test_acc, f1, len(truth),
                               n_correct, correct_to_wrong, asr, changed])
    if eps == 0.0 and not np.array_equal(clean, attacked):
        raise ValueError('Epsilon-zero predictions differ from clean predictions.')
    accs.append(adv_test_acc)

    # Save every epsilon's confusion matrix using a unique filename so none are overwritten.
    eps_label = f'{eps:.2f}'.replace('.', 'p')
    title = f'LSTM-FCN Confusion Matrix on Perturbed Data (epsilon={eps:.2f})'
    plot_path = os.path.join(
        confMatrix_location,
        f'LSTMFCN_confMatrix_advData_eps_{eps_label}.png'
    )
    save_confMatrix(conf_matrix, plot_path, title)
    print(f'Saved confusion matrix: {plot_path}')

    if adv_test_acc < lowest_acc:
        lowest_acc = adv_test_acc
        best_eps = eps


accs = [round(acc * 100,2) for acc in accs]

print(f'LSTM-FCN {model_type} accuracy: {test_acc * 100:.2f}%')
print(f'Best epsilon range percentage: {best_eps} with {model_type} LSTM-FCN accuracy: {lowest_acc * 100:.2f}%')
print(f'Accuracies for all epsilons: {accs}')


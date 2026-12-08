'''
Loads the best FCN surrogate model and the test set used in model distillation
test set uses the same data as the one used in the surrogate model training (y_test are labels predicted by the target model)
Labels of test set are the predictions from the target model assumed to be 'ground truth' for the surrogate model
Generates adversarial samples using PGD attack
Saves adversarial samples for evaluation on the LSTM-FCN model
Runs the FCN surrogate model on the adversarial samples
python adv_sample_gen/PGD_FCN.py 2>&1 | tee adv_sample_gen/defended_30/PGD_FCN.log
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
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

np.random.seed(42)
torch.manual_seed(42)

class FCNClassifier(nn.Module):
    def __init__(self, input_dim, bn_momentum):
        super(FCNClassifier, self).__init__()

        # parameters optimized with lc only
        self.conv1 = nn.Conv1d(in_channels=input_dim, out_channels=128, kernel_size=8, padding=3)
        self.conv2 = nn.Conv1d(in_channels=128, out_channels=256, kernel_size=5, padding=2)
        self.conv3 = nn.Conv1d(in_channels=256, out_channels=128, kernel_size=3, padding=1)
        
        # Batch Normalization layers
        self.bn1 = nn.BatchNorm1d(num_features=128, momentum=bn_momentum, eps=1e-4)
        self.bn2 = nn.BatchNorm1d(num_features=256, momentum=bn_momentum, eps=1e-4)
        self.bn3 = nn.BatchNorm1d(num_features=128, momentum=bn_momentum, eps=1e-4)

        # Global Average Pooling layer
        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x):
        fcn_input = x.transpose(1, 2)# Transpose to (batch_size, input_dim/channels, sequence_length)

        x = F.relu(self.bn1(self.conv1(fcn_input)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))

        x = self.global_avg_pool(x)
        x = torch.flatten(x, start_dim=1)

        return x

def pgd_attack_fcn(surrogate_model, x_batch, y_batch, epsilon_pct, num_iter):
    x_orig = x_batch.clone().detach()  # [B, T, 1] or [B, T]
    x_adv = x_orig.clone().detach().requires_grad_(True)

    # Compute per-sample min, max, range, epsilon, and alpha
    min_vals = x_orig.amin(dim=1, keepdim=True)  # [B, 1, 1]
    max_vals = x_orig.amax(dim=1, keepdim=True)  # [B, 1, 1]
    ranges = max_vals - min_vals                 # [B, 1, 1]

    epsilon = epsilon_pct * ranges               # [B, 1, 1]
    alpha = epsilon / num_iter                   # [B, 1, 1]

    for _ in range(num_iter):
        # Forward pass
        outputs = surrogate_model(x_adv)
        loss = criterion(outputs, y_batch)

        # Backward pass
        surrogate_model.zero_grad()
        loss.backward()

        if x_adv.grad is None:
            raise RuntimeError("Gradients were not computed. Ensure x_adv requires grad and model is in eval mode.")

        with torch.no_grad():
            # PGD update with per-sample step size
            grad_sign = x_adv.grad.sign()
            perturbation = alpha * grad_sign
            x_adv = x_adv + perturbation

            # Project back to per-sample epsilon ball
            total_perturbation = x_adv - x_orig
            total_perturbation = torch.max(torch.min(total_perturbation, epsilon), -epsilon)
            x_adv = x_orig + total_perturbation

            # Clamp to original min-max range of each sample
            x_adv = torch.max(torch.min(x_adv, max_vals), min_vals)

        x_adv.requires_grad_()

    return x_adv.detach()
    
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

def save_confMatrix(matrix, plot_location, epsilon):
    # Create a seaborn heatmap for the confusion matrix
    # Normalize confusion matrix by dividing each row by its sum
    row_sums = matrix.sum(axis=1, keepdims=True)  # Sum of each row (per-class total)
    normalized_matrix = np.divide(matrix, row_sums, where=row_sums != 0)  # Avoid division by zero

    # Create heatmap with normalized values
    plt.figure(figsize=(10, 7))  
    sns.heatmap(normalized_matrix, annot=True, fmt=".2f", cmap="Blues", xticklabels=["INACT", "ACT"], yticklabels=["INACT", "ACT"])

    # Add labels and title
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title(f'FCN Confusion Matrix on Perturbed data (eps={epsilon})')

    # Save the heatmap
    plt.savefig(plot_location)
    plt.close()

    return

device = set_device()

#PGD parameters
num_iter = 25

model_type = 'defended'
window_size = 30

if model_type == 'undefended':
    fcn_model_path = f'/home/anne/scripts/IEEE_revisions/fgsm_new/surrogate_models/undefended/results_fcn/fcn.pth'
    Xtest_path = f'/home/anne/scripts/IEEE_revisions/fgsm_new/surrogate_models/{model_type}/results_fcn/X_test_fcn.pt' # this is the data that we are perturbing
    ytest_path = f'/home/anne/scripts/IEEE_revisions/fgsm_new/surrogate_models/{model_type}/results_fcn/y_test_fcn.pt'
    results_location= f'/home/anne/scripts/IEEE_revisions/pgd_new/adv_sample_gen/{model_type}/results_fcn/'
else:
    fcn_model_path = f'/home/anne/scripts/IEEE_revisions/fgsm_new/surrogate_models/{model_type}_{window_size}/results_fcn/fcn.pth' 
    Xtest_path = f'/home/anne/scripts/IEEE_revisions/fgsm_new/surrogate_models/{model_type}_{window_size}/results_fcn/X_test_fcn.pt' # this is the data that we are perturbing
    ytest_path = f'/home/anne/scripts/IEEE_revisions/fgsm_new/surrogate_models/{model_type}_{window_size}/results_fcn/y_test_fcn.pt'
    results_location= f'/home/anne/scripts/IEEE_revisions/pgd_new/adv_sample_gen/{model_type}_{window_size}/results_fcn/'

# --------------------------------------------
batch_size = 256
learning_rate = 0.08086
input_dim = 1
bn_momentum = 0.956
num_epochs =  1000
# --------------------------------------------

fcn_model = FCNClassifier(input_dim, 
                      bn_momentum).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(fcn_model.parameters(), lr=learning_rate)

# Load best-performing FCN surrogate model
fcn_model.load_state_dict(torch.load(fcn_model_path))
fcn_model.eval()

#load data
X_test = torch.load(Xtest_path).float()
y_test = torch.load(ytest_path).long().reshape(-1).cpu()

print(f'Test Data Shape: {X_test.shape}')
# print('Transposing to get the right shape: [samples, 1, timesteps]')

# X_test = X_test.transpose(1, 2)

# print(f'New Test Data Shape: {X_test.shape}')
# sys.exit()
# Create a Dataset and DataLoader for the test set
test_set = CustomDataset(X_test, y_test)
test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

# Get og predictions
# predictions = []
# with torch.no_grad():
#     for x, _ in test_loader:
#         out = fcn_model(x.to(device))
#         y_hat = torch.argmax(out, dim=1)
#         predictions += y_hat.tolist()

correct_to_misclass = []
misclass_to_correct = []
same = []
adv_accuracies = []

# percentage of apparent magnitude min-max range (1% to 10%)
epsilons = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1]

#Generate adversarial samples
for i, epsilon in enumerate(epsilons):

    print('\n-----------------------------------------------------------------------\n')
    print(f'Epsilon Percentage: {epsilon}')
    
    if epsilon == 0.0:
        adversarial_samples = X_test.clone()
        
        predictions = []
        with torch.no_grad():
            for x, _ in test_loader:
                out = fcn_model(x.to(device))
                y_hat = torch.argmax(out, dim=1)
                predictions += y_hat.tolist()
        
        adv_predictions = predictions


    else:
        adversarial_samples = []

        for x_batch, y_batch in test_loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)

            x_adv = pgd_attack_fcn(
                surrogate_model=fcn_model,
                x_batch = x_batch,
                y_batch = y_batch,
                epsilon_pct = epsilon,
                num_iter = num_iter
                )

            adversarial_samples.append(x_adv.cpu())

        # Save adversarial samples for evaluation on LSTM-FCN
        adversarial_samples = torch.cat(adversarial_samples, dim=0)


        """
        Running model on adversarial samples
        """

        adv_set = CustomDataset(adversarial_samples, y_test)
        adv_loader = DataLoader(adv_set, batch_size=batch_size, shuffle=False)

        adv_predictions = []
        with torch.no_grad():
            for x_adv, _ in adv_loader:
                # batch = batch.permute(0, 2, 1)
                out = fcn_model(x_adv.to(device))
                y_hat = torch.argmax(out, dim=1)
                adv_predictions += y_hat.tolist()

    # Save samples for every epsilon, including zero
    torch.save(adversarial_samples, results_location + f'adv_samples{i}_fcn.pt')
    if epsilon == 0.0:
        saved_path = results_location + f'adv_samples{i}_fcn.pt'
        saved_data = torch.load(saved_path, map_location='cpu')

        print("Loaded input from:", Xtest_path)
        print("Saved output to:", saved_path)

        print("Input matches saved output:",
            torch.equal(X_test.cpu(), saved_data))

        assert torch.equal(X_test.cpu(), saved_data)
    print(f"Saved adversarial samples for epsilon = {epsilon}.")

    # Save FCN predictions on adversarial samples
    adv_predictions_tensor = torch.tensor(adv_predictions, dtype=torch.int64) 
    adv_predictions_tensor = adv_predictions_tensor.view(-1, 1)
    torch.save(adv_predictions_tensor, results_location + f'adv_predictions{i}_fcn.pt')

    # print(f"Saved predictions on adversarial samples for epsilon = {epsilon}.\n")

    # Calculate accuracy
    test_acc = accuracy_score(y_test, adv_predictions)
    adv_accuracies.append(round(test_acc, 2))
    print(f"Test Accuracy: {test_acc * 100:.2f}%")

    # Calculate F1 score
    f1 = f1_score(y_test, adv_predictions, average='weighted')
    print(f"F1 Score: {f1:.2f}")

    # Calculate confusion matrix
    conf_matrix = confusion_matrix(y_test, adv_predictions)
    print("Confusion Matrix:")
    print(conf_matrix)
    save_confMatrix(conf_matrix, results_location  + f'PGD_FCN_confMatrix{i}.png', epsilon) #saves confusion matrix

    # Get a classification report
    class_report = classification_report(y_test, adv_predictions)
    # print("Classification Report:")
    # print(class_report)

    '''
    Analysis
    '''

    # Change y_test, ordered_predictions, and ordered_adv_predictions to numpy arrays
    y_test_np = y_test.numpy()
    predictions = np.array(predictions)
    adv_predictions = np.array(adv_predictions)

    total_samples = len(y_test)
    og_correct = np.array((y_test_np == predictions)).astype(int)
    og_misclass_cnt = np.array((y_test_np != predictions)).sum()
    adv_correct = np.array((y_test_np == adv_predictions)).astype(int)
    adv_misclass_cnt = np.array((y_test_np != adv_predictions)).sum()

    count_correct_to_misclass = 0 # Correctly classified by FCN but misclassified after PGD
    count_misclass_to_correct = 0 # Misclassified by FCN but correctly classified after PGD
    count_same = 0 # No change in classification

    # Lists of indices
    idx_correct_to_misclass = []
    idx_misclass_to_correct = []
    idx_same = []

    for j in range(len(y_test)):
        if og_correct[j] == 1 and adv_correct[j] == 0:
            # Sample {i} was correctly classified by the FCN model but was misclassified after the PGD attack
            count_correct_to_misclass += 1
            idx_correct_to_misclass.append(j)
        elif og_correct[j] == 0 and adv_correct[j] == 1:
            # Sample {i} was misclassified by the FCN model but was correctly classified after the PGD attack
            count_misclass_to_correct += 1
            idx_misclass_to_correct.append(j)
        else:
            # No change in classification
            count_same += 1
            idx_same.append(j)
    
    correct_to_misclass.append(count_correct_to_misclass)
    misclass_to_correct.append(count_misclass_to_correct)
    same.append(count_same)

    print(f"Original misclassified samples: {og_misclass_cnt}")
    print(f"Adversarial misclassified samples: {adv_misclass_cnt}")
    print(f"Correct to Misclassified: {count_correct_to_misclass}")
    print(f"Misclassified to Correct: {count_misclass_to_correct}")
    print(f"Samples with no change in classification: {count_same}\n")

    # Save indices for further analysis
    idx_correct_to_misclass = torch.tensor(idx_correct_to_misclass, dtype=torch.int64)
    idx_misclass_to_correct = torch.tensor(idx_misclass_to_correct, dtype=torch.int64)
    idx_same = torch.tensor(idx_same, dtype=torch.int64)   

    torch.save(idx_correct_to_misclass, results_location + f'idx_correct_to_misclass{i}.pt') 
    torch.save(idx_misclass_to_correct, results_location + f'idx_misclass_to_correct{i}.pt')
    torch.save(idx_same, results_location + f'idx_same{i}.pt')


# print('Right to wrong: ', [round(i/total_samples,2) for i in correct_to_misclass])
# print('Wrong to right: ', [round(i/total_samples,2) for i in misclass_to_correct])
# print('Same: ', [round(i/total_samples,2) for i in same])

print(f"\nTotal samples: {total_samples}")
print('Epsilon Percentages: ', epsilons)
print('Adversarial Accuracies: ', adv_accuracies)
print('Right to wrong: ', correct_to_misclass)
print('Wrong to right: ', misclass_to_correct)
print('Same: ', same)


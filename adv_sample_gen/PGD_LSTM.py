"""
Loads the best LSTM surrogate model and the test set used in model distillation.
The test labels are the target model's predictions and are treated as ground truth
for evaluating the surrogate model.

Generates adversarial samples using iterative PGD, saves them for evaluation on
the LSTM-FCN model, and evaluates the LSTM surrogate on each adversarial set.
python adv_sample_gen/PGD_LSTM.py 2>&1 | tee adv_sample_gen/model_type/PGD_LSTM.log

"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

np.random.seed(42)
torch.manual_seed(42)


class LSTMClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim, layer_dim, output_dim, dropout_prob):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.layer_dim = layer_dim
        self.rnn = nn.LSTM(
            input_dim,
            hidden_dim,
            layer_dim,
            batch_first=True,
            dropout=dropout_prob,
        )
        self.dropout = nn.Dropout(dropout_prob)
        self.batch_norm = nn.BatchNorm1d(hidden_dim)

    def forward(self, x):
        h0, c0 = self.init_hidden(x)
        out, _ = self.rnn(x, (h0, c0))
        out = self.batch_norm(out[:, -1, :])
        out = self.dropout(out)
        return out

    def init_hidden(self, x):
        # Keep hidden states on the same device and with the same dtype as x.
        h0 = torch.zeros(
            self.layer_dim, x.size(0), self.hidden_dim,
            device=x.device, dtype=x.dtype
        )
        c0 = torch.zeros(
            self.layer_dim, x.size(0), self.hidden_dim,
            device=x.device, dtype=x.dtype
        )
        return h0, c0


def pgd_attack_lstm(surrogate_model, x_batch, y_batch, epsilon_pct, num_iter):
    """
    Iterative, non-random-start PGD.

    The per-sample perturbation budget is epsilon_pct times that sample's
    original peak-to-peak range. Each iteration projects the cumulative
    perturbation into the epsilon ball and clamps the result to the original
    sample's min/max range.
    """
    if num_iter < 1:
        raise ValueError("num_iter must be at least 1.")

    x_orig = x_batch.detach()
    x_adv = x_orig.clone().detach()

    min_vals = x_orig.amin(dim=1, keepdim=True)
    max_vals = x_orig.amax(dim=1, keepdim=True)
    ranges = max_vals - min_vals

    epsilon = epsilon_pct * ranges
    alpha = epsilon / num_iter

    for _ in range(num_iter):
        x_adv = x_adv.detach().requires_grad_(True)

        # Disable cuDNN for the recurrent forward/backward used to obtain
        # input gradients. The model itself remains in eval mode, matching FGSM.
        with torch.backends.cudnn.flags(enabled=False):
            outputs = surrogate_model(x_adv)
            loss = criterion(outputs, y_batch)
            grad = torch.autograd.grad(loss, x_adv, only_inputs=True)[0]

        with torch.no_grad():
            x_adv = x_adv + alpha * grad.sign()

            perturbation = x_adv - x_orig
            perturbation = torch.maximum(
                torch.minimum(perturbation, epsilon), -epsilon
            )
            x_adv = x_orig + perturbation

            x_adv = torch.maximum(
                torch.minimum(x_adv, max_vals), min_vals
            )

    return x_adv.detach()


class CustomDataset(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def set_device():
    if torch.cuda.is_available():
        print("GPU is available")
        return torch.device("cuda")
    print("GPU is not available, using CPU instead")
    return torch.device("cpu")


def save_confMatrix(matrix, plot_location, epsilon):
    row_sums = matrix.sum(axis=1, keepdims=True)
    normalized_matrix = np.divide(
        matrix,
        row_sums,
        out=np.zeros_like(matrix, dtype=float),
        where=row_sums != 0,
    )

    plt.figure(figsize=(10, 7))
    sns.heatmap(
        normalized_matrix,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=["INACT", "ACT"],
        yticklabels=["INACT", "ACT"],
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(f"LSTM Confusion Matrix on PGD-Perturbed Data (epsilon={epsilon:.2f})")
    plt.tight_layout()
    plt.savefig(plot_location, dpi=300)
    plt.close()


device = set_device()

model_type = "undefended"
window_size = "haar"

# PGD-specific parameter
num_iter = 25

# Use the same surrogate checkpoint and test data as the current FGSM_LSTM script.
# Keep PGD outputs separate from FGSM outputs.
if model_type == "undefended":
    lstm_model_path = (
        f"/home/anne/scripts/IEEE_revisions/fgsm_new/"
        f"surrogate_models/{model_type}/results_lstm/lstm.pth"
    )
    Xtest_path = (
        f"/home/anne/scripts/IEEE_revisions/fgsm_new/"
        f"surrogate_models/{model_type}/results_lstm/X_test_lstm.pt"
    )
    ytest_path = (
        f"/home/anne/scripts/IEEE_revisions/fgsm_new/"
        f"surrogate_models/{model_type}/results_lstm/y_test_lstm.pt"
    )
    results_location = (
        f"/home/anne/scripts/IEEE_revisions/pgd_new/adv_sample_gen/{model_type}/results_lstm/"
    )
else:
    lstm_model_path = (
        f"/home/anne/scripts/IEEE_revisions/fgsm_new/"
        f"surrogate_models/{model_type}_{window_size}/results_lstm/lstm.pth"
    )
    Xtest_path = (
        f"/home/anne/scripts/IEEE_revisions/fgsm_new/"
        f"surrogate_models/{model_type}_{window_size}/results_lstm/X_test_lstm.pt"
    )
    ytest_path = (
        f"/home/anne/scripts/IEEE_revisions/fgsm_new/"
        f"surrogate_models/{model_type}_{window_size}/results_lstm/y_test_lstm.pt"
    )
    results_location = (
        f"/home/anne/scripts/IEEE_revisions/pgd_new/adv_sample_gen/"
        f"{model_type}_{window_size}/results_lstm/"
    )

Path(results_location).mkdir(parents=True, exist_ok=True)

# Match the hyperparameters in the current FGSM_LSTM script.
batch_size = 64
input_dim = 1
hidden_dim = 64
lstm_layers = 2
output_dim = 2
num_epochs = 1000
learning_rate = 0.00189
dropout_prob = 0.152

lstm_model = LSTMClassifier(
    input_dim,
    hidden_dim,
    lstm_layers,
    output_dim,
    dropout_prob,
).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(lstm_model.parameters(), lr=learning_rate)

# Load the FGSM-matched surrogate checkpoint and keep the model in eval mode.
lstm_model.load_state_dict(torch.load(lstm_model_path, map_location=device))
lstm_model.eval()

# Load the exact test tensors used by FGSM_LSTM.
X_test = torch.load(Xtest_path, map_location="cpu").float()
y_test = torch.load(ytest_path, map_location="cpu").long().view(-1)

if len(X_test) != len(y_test):
    raise ValueError(
        f"X_test and y_test have different sample counts: "
        f"{len(X_test)} vs {len(y_test)}"
    )

print(f"Test Data Shape: {X_test.shape}")
print(f"Test Labels Shape: {y_test.shape}")

test_set = CustomDataset(X_test, y_test)
test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

# Calculate baseline predictions once, using the unperturbed test set.
predictions = []
with torch.no_grad():
    for x_batch, _ in test_loader:
        outputs = lstm_model(x_batch.to(device))
        predictions.extend(torch.argmax(outputs, dim=1).cpu().tolist())

y_test_np = y_test.numpy()
predictions_np = np.asarray(predictions)

epsilons = [
    0.00, 0.01, 0.02, 0.03, 0.04, 0.05,
    0.06, 0.07, 0.08, 0.09, 0.10,
]

correct_to_misclass = []
misclass_to_correct = []
same = []
adv_accuracies = []

for i, epsilon in enumerate(epsilons):
    print("\n-----------------------------------------------------------------------\n")
    print(f"Epsilon Percentage: {epsilon:.2f}")

    if epsilon == 0.0:
        adversarial_samples = X_test.clone()
        adv_predictions = predictions.copy()
    else:
        adversarial_batches = []

        for x_batch, y_batch in test_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            x_adv = pgd_attack_lstm(
                surrogate_model=lstm_model,
                x_batch=x_batch,
                y_batch=y_batch,
                epsilon_pct=epsilon,
                num_iter=num_iter,
            )
            adversarial_batches.append(x_adv.cpu())

        adversarial_samples = torch.cat(adversarial_batches, dim=0)

        adv_set = CustomDataset(adversarial_samples, y_test)
        adv_loader = DataLoader(
            adv_set, batch_size=batch_size, shuffle=False
        )

        adv_predictions = []
        with torch.no_grad():
            for x_adv, _ in adv_loader:
                outputs = lstm_model(x_adv.to(device))
                adv_predictions.extend(
                    torch.argmax(outputs, dim=1).cpu().tolist()
                )

    # Save adversarial samples and corresponding surrogate predictions.
    torch.save(
        adversarial_samples,
        results_location + f"adv_samples{i}_lstm.pt",
    )
    adv_predictions_tensor = torch.tensor(
        adv_predictions, dtype=torch.int64
    ).view(-1, 1)
    torch.save(
        adv_predictions_tensor,
        results_location + f"adv_predictions{i}_lstm.pt",
    )

    # Metrics use the unchanged numeric labels: 0 = INACT, 1 = ACT.
    test_acc = accuracy_score(y_test_np, adv_predictions)
    adv_accuracies.append(round(test_acc, 4))
    f1 = f1_score(
        y_test_np, adv_predictions, average="weighted", zero_division=0
    )

    conf_matrix = confusion_matrix(
        y_test_np, adv_predictions, labels=[0, 1]
    )
    class_report = classification_report(
        y_test_np,
        adv_predictions,
        labels=[0, 1],
        target_names=["INACT", "ACT"],
        zero_division=0,
    )

    print(f"Test Accuracy: {test_acc * 100:.2f}%")
    print(f"Weighted F1 Score: {f1:.4f}")
    print("Confusion Matrix (rows=true, columns=predicted; INACT, ACT):")
    print(conf_matrix)
    print("Classification Report:")
    print(class_report)

    save_confMatrix(
        conf_matrix,
        results_location + f"PGD_lstm_confMatrix{i}.png",
        epsilon,
    )

    # Compare each epsilon's predictions against the same baseline predictions.
    og_correct = y_test_np == predictions_np
    adv_correct = y_test_np == np.asarray(adv_predictions)

    idx_correct_to_misclass = np.where(og_correct & ~adv_correct)[0]
    idx_misclass_to_correct = np.where(~og_correct & adv_correct)[0]
    idx_same = np.where(og_correct == adv_correct)[0]

    count_correct_to_misclass = len(idx_correct_to_misclass)
    count_misclass_to_correct = len(idx_misclass_to_correct)
    count_same = len(idx_same)

    correct_to_misclass.append(count_correct_to_misclass)
    misclass_to_correct.append(count_misclass_to_correct)
    same.append(count_same)

    print(f"Original misclassified samples: {(~og_correct).sum()}")
    print(f"Adversarial misclassified samples: {(~adv_correct).sum()}")
    print(f"Correct to Misclassified: {count_correct_to_misclass}")
    print(f"Misclassified to Correct: {count_misclass_to_correct}")
    print(f"Samples with no change in correctness: {count_same}\n")

    torch.save(
        torch.tensor(idx_correct_to_misclass, dtype=torch.int64),
        results_location + f"idx_correct_to_misclass{i}.pt",
    )
    torch.save(
        torch.tensor(idx_misclass_to_correct, dtype=torch.int64),
        results_location + f"idx_misclass_to_correct{i}.pt",
    )
    torch.save(
        torch.tensor(idx_same, dtype=torch.int64),
        results_location + f"idx_same{i}.pt",
    )

print(f"\nTotal samples: {len(y_test_np)}")
print("Epsilons:", epsilons)
print("Adversarial Accuracies:", adv_accuracies)
print("Right to wrong:", correct_to_misclass)
print("Wrong to right:", misclass_to_correct)
print("Same:", same)

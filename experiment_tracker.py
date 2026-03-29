import pandas as pd
import torch
import torch.nn as nn
import numpy as np
import itertools
import json
import time
import matplotlib.pyplot as plt


# Load Data

df = pd.read_csv("data/housing.csv")


df.columns = df.columns.str.strip()
print("Columns:", df.columns)


target_col = df.columns[-1]

X = df.drop(target_col, axis=1).values
y = df[target_col].values

X_tensor = torch.tensor(X, dtype=torch.float32)
y_tensor = torch.tensor(y, dtype=torch.float32).view(-1, 1)


# Model

class HousingModel(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1)
        )

    def forward(self, x):
        return self.model(x)


# Train Function

def train_model(X_tensor, y_tensor, config):
    torch.manual_seed(42)

    # Shuffle
    indices = torch.randperm(len(X_tensor))
    X = X_tensor[indices]
    y = y_tensor[indices]

    # Split
    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    model = HousingModel(X.shape[1], config["hidden"])
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    loss_fn = nn.MSELoss()

    start = time.time()

    for epoch in range(config["epochs"]):
        preds = model(X_train)
        loss = loss_fn(preds, y_train)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    train_loss = loss.item()

    # Evaluation
    model.eval()
    with torch.no_grad():
        preds = model(X_test).numpy().flatten()

    actual = y_test.numpy().flatten()

    test_loss = np.mean((actual - preds) ** 2)
    mae = np.mean(np.abs(actual - preds))

    ss_res = np.sum((actual - preds) ** 2)
    ss_tot = np.sum((actual - np.mean(actual)) ** 2)
    r2 = 1 - (ss_res / ss_tot)

    elapsed = time.time() - start

    return {
        "train_loss": train_loss,
        "test_loss": test_loss,
        "mae": mae,
        "r2": r2,
        "time": elapsed
    }


# Hyperparameter Grid

learning_rates = [0.0001, 0.001, 0.01, 0.1]
hidden_sizes = [16, 32, 64]
epochs_list = [50, 100, 150]

configs = list(itertools.product(learning_rates, hidden_sizes, epochs_list))

# ======================
# Run Experiments
# ======================
results = []

for lr, hidden, epochs in configs:
    config = {
        "lr": lr,
        "hidden": hidden,
        "epochs": epochs
    }

    metrics = train_model(X_tensor, y_tensor, config)
result = {
    "lr": float(config["lr"]),
    "hidden": int(config["hidden"]),
    "epochs": int(config["epochs"]),
    "train_loss": float(metrics["train_loss"]),
    "test_loss": float(metrics["test_loss"]),
    "mae": float(metrics["mae"]),
    "r2": float(metrics["r2"]),
    "time": float(metrics["time"])
}
results.append(result)

print(f"Done: {config} → MAE: {metrics['mae']:.2f}")

# ======================
# Save JSON
# ======================
with open("experiments.json", "w") as f:
    json.dump(results, f, indent=4)

# ======================
# Leaderboard
# ======================
results_sorted = sorted(results, key=lambda x: x["mae"])

print("\nTop 10 Results:\n")
print("Rank | LR | Hidden | Epochs | MAE | R2 | Time")

for i, r in enumerate(results_sorted[:10]):
    print(f"{i+1} | {r['lr']} | {r['hidden']} | {r['epochs']} | {r['mae']:.2f} | {r['r2']:.2f} | {r['time']:.2f}")

# ======================
# Plot
# ======================
lrs = [r["lr"] for r in results]
maes = [r["mae"] for r in results]

plt.scatter(lrs, maes)
plt.xlabel("Learning Rate")
plt.ylabel("MAE")
plt.title("MAE vs Learning Rate")

plt.savefig("experiment_summary.png")
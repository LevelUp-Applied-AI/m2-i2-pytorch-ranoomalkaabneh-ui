"""
Integration 2 — PyTorch: Housing Price Prediction
Module 2 — Programming for AI & Data Science

Complete each section below. Remove the TODO: comments and pass statements
as you implement each section. Do not change the overall structure.

Before running this script, install PyTorch:
    pip install torch --index-url https://download.pytorch.org/whl/cpu
"""


import pandas as pd
import numpy as np
import torch
import torch.nn as nn

# ─── Model Definition ─────────────────────────────────────────────────────────

class HousingModel(nn.Module):
    """Neural network for predicting housing prices from property features.

    Architecture: Linear(5, 32) -> ReLU -> Linear(32, 1)
    """

    def __init__(self):
        """Define the model layers."""
        super().__init__()
        self.layer1 = nn.Linear(5, 32)
        self.relu = nn.ReLU()
        self.layer2 = nn.Linear(32, 1)

    def forward(self, x):
        x = self.layer1(x)
        x = self.relu(x)
        x = self.layer2(x)
        return x
        """Define the forward pass.

        Args:
            x (torch.Tensor): Input tensor of shape (N, 5).

        Returns:
            torch.Tensor: Predictions of shape (N, 1).
        """
        
          
        


# ─── Main Training Script ─────────────────────────────────────────────────────

def main():
    """Load data, train HousingModel, and save predictions."""

    # ── 1. Load Data ──────────────────────────────────────────────────────────
    df = pd.read_csv("data/housing.csv") 
    print(df.shape)
    # ── 2. Separate Features and Target ──────────────────────────────────────
    feature_cols = ['area_sqm', 'bedrooms', 'floor', 'age_years', 'distance_to_center_km']
    X = df[feature_cols]
    y_mean = df[['price_jod']].mean()
    y_std = df[['price_jod']].std()
    y = (df[['price_jod']] - y_mean) / y_std
    # ── 3. Standardize Features ───────────────────────────────────────────────
    X_mean = X.mean()
    X_std = X.std()
    X_scaled = (X - X_mean) / X_std
    # Why: features have very different scales; standardization ensures
    #      gradient updates are balanced across all input dimensions.

    # ── 4. Convert to Tensors ─────────────────────────────────────────────────
    X_tensor = torch.tensor(X_scaled.values, dtype=torch.float32)
    y_tensor = torch.tensor(y.values, dtype=torch.float32)

    print(f"X shape: {X_tensor.shape}")   # Should be torch.Size([200, 5])
    print(f"y shape: {y_tensor.shape}")   # Should be torch.Size([200, 1])

    # ── 5. Instantiate Model, Loss, and Optimizer ─────────────────────────────
    model = HousingModel()
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    # ── 6. Training Loop ──────────────────────────────────────────────────────
    num_epochs = 100
    for epoch in range(num_epochs):
   # Forward pass: run input through the model
       predictions = model(X_tensor)

    # Compute loss: how wrong are the predictions?
       loss = criterion(predictions, y_tensor)

    # Reset gradients — MUST happen before backward
       optimizer.zero_grad()

    # Backward pass: compute gradients
       loss.backward()

    # Update weights
       optimizer.step()

    # Print progress every 10 epochs
       if epoch % 10 == 0:
         print(f"Epoch {epoch:3d}: Loss = {loss.item():.4f}")


    # ── 7. Save Predictions ───────────────────────────────────────────────────
   # Generate predictions (no gradient tracking needed for inference)
    with torch.no_grad():
      predictions_tensor = model(X_tensor)

   # Convert to numpy and create a DataFrame
    predictions_np = predictions_tensor.numpy().flatten()
    actuals_np = y_tensor.numpy().flatten()

    results_df = pd.DataFrame({
    'actual': actuals_np,
    'predicted': predictions_np
})

    results_df.to_csv('predictions.csv', index=False)
    print("Saved predictions.csv")


if __name__ == "__main__":
    main()

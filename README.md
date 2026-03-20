[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/YUvA8hIt)
# Integration 2 — PyTorch: Housing Price Prediction

**Module 2 — Programming for AI & Data Science**

See the [Module 2 Integration Task Guide](https://levelup-applied-ai.github.io/aispire-14005-pages/modules/module-2/learner/integration-guide) for full instructions.

---

## Quick Reference

**File to complete:** `train.py`

**Install PyTorch before running:**
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

**Branch:** `integration-2/pytorch`

**Submit:** PR URL → TalentLMS Unit 8 text field
#  PyTorch Housing Price Prediction — Integration Notes

##  1. What the Model Predicts

This model predicts **apartment prices in Jordan (price_jod)** using five input features:

* **area_sqm**: Apartment size in square meters
* **bedrooms**: Number of bedrooms
* **floor**: Floor number
* **age_years**: Building age
* **distance_to_center_km**: Distance from the city center

The output is a single continuous value representing the predicted price in Jordanian Dinars (JOD).

---

## 2. Training Configuration

* **Epochs**: 100
* **Learning Rate**: 0.01
* **Optimizer**: Adam
* **Loss Function**: Mean Squared Error (MSELoss)

The model is a feedforward neural network with:

* Input layer (5 features)
* Hidden layer (32 neurons + ReLU activation)
* Output layer (1 value)

---

## 3. Training Outcome

* The training loss decreased significantly over time.
* Initial loss: **~1.15**
* Final loss: **~0.14**

This indicates that the model successfully learned patterns from the data and improved its predictions during training.

---

## 4. Behavioral Observation

> The loss decreased rapidly in the first 20 epochs and then gradually leveled off, indicating that the model learned the main patterns early and then fine-tuned its weights over time.

Additional observation:

> Initially, the loss was extremely high when the target variable was not standardized. After scaling both input features and the target variable, training became stable and much more effective.

---

## Summary

The model demonstrates effective learning on a small dataset by properly applying feature and target standardization. It achieves stable convergence and produces reasonable predictions for housing prices.

---


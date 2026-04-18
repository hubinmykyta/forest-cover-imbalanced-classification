# Imbalanced Data Classification: Forest Habitat Detection

An end-to-end Machine Learning pipeline designed to solve a highly imbalanced binary classification problem in an ecological context.

## 📌 Project Overview
The objective is to accurately detect a rare forest habitat ("Spruce/Fir") against a massive background of other forest types using cartographic variables. Due to the high cost of "False Positives" in ecological expeditions, the model is strictly optimized for **Precision** and **PR-AUC** rather than standard Accuracy.

## 🛠️ Tech Stack
* **Language:** Python
* **Machine Learning:** Scikit-Learn (LogisticRegression, PCA, StandardScaler, PolynomialFeatures)
* **Pipeline Management:** Scikit-Learn Pipeline & ColumnTransformer
* **Data Visualisation:** Matplotlib, Seaborn

## 🔬 Methodology & Results
* **Pipeline:** Built a robust data pipeline including StandardScaler for continuous variables and Polynomial Features to capture non-linear geographical relationships.
* **Hyperparameter Tuning:** Evaluated various polynomial degrees (1, 2, 4) and L2 regularization strengths ($C=0.1, 1, 10$).
* **Dimensionality Reduction:** Used PCA (Principal Component Analysis) to visualize decision boundaries and observe how model complexity affects the separation of classes.
* **Results:** The optimal model ($C=10$, 4th-degree polynomial) achieved an **F1-score of 0.731** on the test set, successfully minimizing costly false alarms while maintaining a strong PR-AUC.

## 🚀 How to Run
1. Clone the repository.
2. Install dependencies: `pip install scikit-learn pandas numpy matplotlib seaborn`
3. The notebook will automatically fetch the `covtype` dataset via `sklearn.datasets`. Run the cells to reproduce the decision boundary plots and confusion matrices.

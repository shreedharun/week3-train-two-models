# Week 3: Train Two Models

Compares **Logistic Regression** and **Random Forest** on the scikit-learn Breast Cancer dataset (binary classification).

## Files
- `Week3_Train_Two_Models.ipynb` – full notebook (open in Google Colab)
- `train_models.py` – same code as a script
- `confusion_matrices.png` – confusion matrices for both models
- `Week3_Report.docx` – 2–3 page report

## Results (20% test set, random_state=42)
| Model | Accuracy | Precision | Recall |
|---|---|---|---|
| Logistic Regression | 0.9825 | 0.9861 | 0.9861 |
| Random Forest | 0.9561 | 0.9589 | 0.9722 |

Logistic Regression performed better.

## Run
```
pip install scikit-learn pandas matplotlib
python train_models.py
```

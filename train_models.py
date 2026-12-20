import pandas as pd, numpy as np, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, ConfusionMatrixDisplay

data = load_breast_cancer(as_frame=True)
X, y = data.data, data.target   # 1 = benign, 0 = malignant
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler().fit(X_train)
Xtr_s, Xte_s = scaler.transform(X_train), scaler.transform(X_test)

log_reg = LogisticRegression(max_iter=1000, random_state=42).fit(Xtr_s, y_train)
rf = RandomForestClassifier(n_estimators=200, random_state=42).fit(X_train, y_train)

res = {}
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for ax, (name, model, Xt) in zip(axes, [("Logistic Regression", log_reg, Xte_s), ("Random Forest", rf, X_test)]):
    p = model.predict(Xt)
    res[name] = dict(accuracy=accuracy_score(y_test, p), precision=precision_score(y_test, p),
                     recall=recall_score(y_test, p), cm=confusion_matrix(y_test, p).tolist())
    ConfusionMatrixDisplay(confusion_matrix(y_test, p), display_labels=["Malignant", "Benign"]).plot(ax=ax, colorbar=False)
    ax.set_title(name)
plt.tight_layout(); plt.savefig("confusion_matrices.png", dpi=150)

table = pd.DataFrame(res).T[["accuracy", "precision", "recall"]].round(4)
print(table); print(json.dumps({k: v["cm"] for k, v in res.items()}))
json.dump(res, open("results.json", "w"))

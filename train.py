import os

import mlflow
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
mlflow.set_experiment("digits")

X, y = load_digits(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

candidates = [
    ("logreg_C0.01", LogisticRegression(C=0.01, max_iter=5000)),
    ("logreg_C1", LogisticRegression(C=1.0, max_iter=5000)),
    ("svc_C1", SVC(C=0.1, gamma=0.001)),
    ("svc_C10", SVC(C=10.0, gamma=0.001)),
]

results = []
for name, model in candidates:
    with mlflow.start_run(run_name=name):
        model.fit(X_train, y_train)
        accuracy = model.score(X_test, y_test)
        mlflow.log_params({"model": type(model).__name__, "C":model.C})
        mlflow.log_metric("accuracy", accuracy)
        info = mlflow.sklearn.log_model(model, name="model", registered_model_name="digits")
        results.append((accuracy, info.registered_model_version, name))

for accuracy, version, name in results:
    print(f"버전 {version} {name:14s} 정확도 {accuracy:4f}")        

best = max(results, key=lambda r: r[0])
print(f"\n서빙할 버전 : {best[1]} ({best[2]})")

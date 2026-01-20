import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier

# Load and preprocess data
df = pd.read_csv("earthquake_data.csv")
df = df.dropna(subset=['sig', 'gap', 'alert', 'depth', 'mmi', 'tsunami'])
df = df[df['depth'] > 0]

alert_map = {'green': 1, 'yellow': 2, 'orange': 3, 'red': 4}
df['alert_numeric'] = df['alert'].map(alert_map).fillna(1)

wp, wv, wE, wF, wH = 0.2, 0.2, 0.2, 0.2, 0.2
df['risk_score'] = (
    wp * df['sig'] +
    wv * df['gap'] +
    wE * df['alert_numeric'] +
    wF * (1 / df['depth']) +
    wH * df['mmi']
)

np.random.seed(42)
df['distance_m'] = np.random.uniform(1000, 10000, size=len(df))
df['propagation_delay'] = df['distance_m'] / 1500
Psense, tsense, Ptransmit = 2.0, 1.0, 5.0
df['energy_usage'] = Psense * tsense + Ptransmit * df['propagation_delay']

X = df[['risk_score', 'propagation_delay', 'energy_usage']].values
y = df['tsunami'].astype(int).values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.35, random_state=42)

# Define models
models = {
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "SVM": SVC(kernel='rbf', C=1.0),
    "RandomForest": RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    "LogisticRegression": LogisticRegression(max_iter=1000),
    "GradientBoosting": GradientBoostingClassifier(),
    "NaiveBayes": GaussianNB(),
    "MLP": MLPClassifier(max_iter=1000)
}

# Evaluate all models
print("Non-FL Centralized Evaluation:\n")
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='macro')
    prec = precision_score(y_test, y_pred, average='macro')
    recall = recall_score(y_test, y_pred, average='macro')
    
    print(f"{name}:\n Accuracy: {acc:.4f}, F1: {f1:.4f}, Precision: {prec:.4f}, Recall: {recall:.4f}\n")

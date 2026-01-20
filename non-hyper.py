# client_RFSK.py with Basic (Non-Tuned) Model Support

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn import metrics
import flwr as fl
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings


def plot_feature_distributions(df):
    plt.figure(figsize=(6, 4))
    plt.hist(df['risk_score'], bins=20, color='steelblue', edgecolor='black')
    plt.title("Risk Score Distribution")
    plt.xlabel("Risk Score")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(6, 4))
    plt.hist(df['propagation_delay'], bins=20, color='darkorange', edgecolor='black')
    plt.title("Propagation Delay Distribution")
    plt.xlabel("Delay (s)")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(6, 4))
    plt.hist(df['energy_usage'], bins=20, color='forestgreen', edgecolor='black')
    plt.title("Energy Usage Distribution")
    plt.xlabel("Energy (Joules)")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.show()


def load_and_preprocess(plot=True):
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
    df['ttransmit'] = df['propagation_delay']
    df['energy_usage'] = Psense * tsense + Ptransmit * df['ttransmit']

    if plot:
        plot_feature_distributions(df)

    X = df[['risk_score', 'propagation_delay', 'energy_usage']].values
    y = df['tsunami'].astype(int).values
    X_train, X_test, Y_train, Y_test = train_test_split(X, y, test_size=0.35, random_state=42, shuffle=True)
    return X_train, X_test, Y_train, Y_test


def evaluate(model, X_test, Y_test):
    predictions = model.predict(X_test)
    accuracy = metrics.accuracy_score(Y_test, predictions)
    f1_score = metrics.f1_score(Y_test, predictions, average='macro')
    precision = metrics.precision_score(Y_test, predictions, average='macro')
    recall = metrics.recall_score(Y_test, predictions, average='macro')

    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(f"F1 Score: {f1_score:.4f}")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall: {recall * 100:.2f}%")

    return 0.0, accuracy


def main(model_type):
    X_train, X_test, Y_train, Y_test = load_and_preprocess(plot=True)

    if model_type == "knn":
        model = KNeighborsClassifier(n_neighbors=5)
    elif model_type == "svm":
        model = SVC(kernel='rbf', C=1.0)
    elif model_type == "random_forest":
        model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    elif model_type == "xgboost":
        model = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
    elif model_type == "logistic_regression":
        model = LogisticRegression(max_iter=1000)
    elif model_type == "gradient_boosting":
        model = GradientBoostingClassifier()
    elif model_type == "naive_bayes":
        model = GaussianNB()
    elif model_type == "mlp":
        model = MLPClassifier(max_iter=1000)
    else:
        raise ValueError("Invalid model_type provided.")

    class FederatedClient(fl.client.NumPyClient):
        def get_parameters(self, config):
            return []

        def set_parameters(self, parameters):
            pass

        def fit(self, parameters, config):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(X_train, Y_train)
            return self.get_parameters(config), len(X_train), {}

        def evaluate(self, parameters, config):
            loss, accuracy = evaluate(model, X_test, Y_test)
            return loss, len(X_test), {"accuracy": accuracy}

    fl.client.start_numpy_client(server_address="localhost:8080", client=FederatedClient())


if __name__ == "__main__":
    print("Choose model: 'random_forest', 'knn', 'svm', 'xgboost', 'logistic_regression', 'gradient_boosting', 'naive_bayes', 'mlp'")
    model_type = input("Enter model type: ").strip().lower()
    main(model_type)

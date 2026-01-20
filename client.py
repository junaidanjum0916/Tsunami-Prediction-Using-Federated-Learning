# client_RFSK.py with Extended Model Support and Hyperparameter Tuning

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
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


def tune_and_select_model(model_type, X_train, Y_train):
    if model_type == "knn":
        param_grid = {
            'n_neighbors': [3, 5, 7],
            'weights': ['uniform', 'distance'],
            'p': [1, 2]
        }
        grid = GridSearchCV(KNeighborsClassifier(), param_grid, cv=3, scoring='f1_macro')

    elif model_type == "svm":
        param_grid = {
            'C': [0.1, 1, 10],
            'kernel': ['linear', 'rbf'],
            'gamma': ['scale', 'auto']
        }
        grid = GridSearchCV(SVC(), param_grid, cv=3, scoring='f1_macro')

    elif model_type == "random_forest":
        param_grid = {
            'n_estimators': [100, 200],
            'max_depth': [5, 10, None],
            'min_samples_split': [2, 5],
            'min_samples_leaf': [1, 2]
        }
        grid = GridSearchCV(RandomForestClassifier(random_state=42), param_grid, cv=3, scoring='f1_macro')

    elif model_type == "xgboost":
        param_grid = {
            'n_estimators': [100, 200],
            'max_depth': [3, 6],
            'learning_rate': [0.01, 0.1],
            'subsample': [0.7, 1.0],
            'colsample_bytree': [0.7, 1.0]
        }
        grid = GridSearchCV(XGBClassifier(use_label_encoder=False, eval_metric='logloss'), param_grid, cv=3, scoring='f1_macro')

    elif model_type == "logistic_regression":
        param_grid = {
            'C': [0.01, 0.1, 1, 10],
            'penalty': ['l2'],
            'solver': ['lbfgs']
        }
        grid = GridSearchCV(LogisticRegression(max_iter=1000), param_grid, cv=3, scoring='f1_macro')

    elif model_type == "gradient_boosting":
        param_grid = {
            'n_estimators': [100, 200],
            'learning_rate': [0.05, 0.1],
            'max_depth': [3, 5]
        }
        grid = GridSearchCV(GradientBoostingClassifier(), param_grid, cv=3, scoring='f1_macro')

    elif model_type == "naive_bayes":
        model = GaussianNB()
        model.fit(X_train, Y_train)
        return model

    elif model_type == "mlp":
        param_grid = {
            'hidden_layer_sizes': [(50,), (100,), (50, 50)],
            'activation': ['relu', 'tanh'],
            'solver': ['adam']
        }
        grid = GridSearchCV(MLPClassifier(max_iter=1000), param_grid, cv=3, scoring='f1_macro')

    else:
        raise ValueError("Invalid model_type provided.")

    grid.fit(X_train, Y_train)
    print(f"\n✅ Best parameters for {model_type}: {grid.best_params_}\n")
    return grid.best_estimator_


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
    best_model = tune_and_select_model(model_type, X_train, Y_train)

    class FederatedClient(fl.client.NumPyClient):
        def get_parameters(self, config):
            return []

        def set_parameters(self, parameters):
            pass

        def fit(self, parameters, config):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                best_model.fit(X_train, Y_train)
            return self.get_parameters(config), len(X_train), {}

        def evaluate(self, parameters, config):
            loss, accuracy = evaluate(best_model, X_test, Y_test)
            return loss, len(X_test), {"accuracy": accuracy}

    fl.client.start_numpy_client(server_address="localhost:8080", client=FederatedClient())


if __name__ == "__main__":
    print("Choose model: 'random_forest', 'knn', 'svm', 'xgboost', 'logistic_regression', 'gradient_boosting', 'naive_bayes', 'mlp'")
    model_type = input("Enter model type: ").strip().lower()
    main(model_type)

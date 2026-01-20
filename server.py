# server.py
import flwr as fl

if __name__ == "__main__":
    # Define strategy using only supported arguments
    strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        on_fit_config_fn=lambda rnd: {"round": rnd},
        on_evaluate_config_fn=lambda rnd: {"val_round": rnd}
    )

    print("Starting Federated Server with FedAvg Strategy...")
    fl.server.start_server(
        server_address="localhost:8080",
        config=fl.server.ServerConfig(num_rounds=5),
        strategy=strategy
    )

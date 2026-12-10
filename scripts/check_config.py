
from src.config import load_config


def main():

    config = load_config()

    print("Nom du projet :", config["project"]["name"])

    print("Actif principal :", config["market"]["target_ticker"])

    print("Indicateur :", config["market"]["market_ticker"])

    print("Capital :", config["strategy"]["initial_capital"])

    print("Horizon :", config["forecast"]["horizon"])


if __name__ == "__main__":
    main()

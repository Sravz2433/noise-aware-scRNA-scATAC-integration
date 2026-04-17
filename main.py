from src.training.train import train_model
import yaml

def main():
    with open("configs/config.yaml", "r") as f:
        config = yaml.safe_load(f)

    train_model(config)

if __name__ == "__main__":
    main()
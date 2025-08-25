import yaml

def load_config(path): #loads config file from file path
    with open(path, "r") as f:
        return yaml.safe_load(f)

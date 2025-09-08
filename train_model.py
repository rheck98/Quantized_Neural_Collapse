from utils import load_config, get_wandb_names, get_loss_function, get_optimizer, get_scheduler
from data_loading import DataLoaderManager
from nc_metrics import get_NC_statistics
from model_wrappers import ModelWithFeatures, QATWrapper
from model_loading import load_model_from_config
from qat import MinMaxObserver

import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
from torch.utils.data import DataLoader
import wandb
import yaml
import argparse



# --------- Load config file from passed argument
parser = argparse.ArgumentParser(description="Train a model with a config file")
parser.add_argument('--config', type=str, default='config.example.yaml', help='Name of YAML config file, in configs directory')
args = parser.parse_args()

config_file = args.config 
config_path = os.path.join('configs', args.config)
config = load_config(config_path)
device = torch.device("cuda:6" if torch.cuda.is_available() else "cpu")

#-------- Load data -----------
train_loader, test_loader = DataLoaderManager(config).get_loaders()

# ------- Load model with features and QAT, if selected ------------
model = load_model_from_config(config)
model.to(device)

# ------Training Set-Up ---------
loss_fn = get_loss_function(config)
optimizer = get_optimizer(config, model.parameters())
lr_scheduler = get_scheduler(config, optimizer)
epochs = config["training"]["epochs"]

# --------- wandb logging -----------
project_name , run_name = get_wandb_names(config)

def main():
    start_time = time.time() #we will time the full training
    config_artifact = wandb.Artifact("config_file", type="config")
    config_artifact.add_file(os.path.join(config_path))
    wandb.log_artifact(config_artifact) 
    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0
        total_batches = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits, _ = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            total_batches += 1
        avg_loss = total_loss / total_batches
        lr_scheduler.step()
        #Collect NC statistics each epoch and log to wandb
        metrics = get_NC_statistics(model, train_loader, device)
        metrics["train_loss"]=avg_loss
        wandb.log(metrics, step = ep)
        print(f"{ep} done")
    end_time = time.time()
    total_time = end_time - start_time
    wandb.log({"Training Stats / total_training_time_sec": total_time})
    wandb.finish()

if __name__ == "__main__":
    wandb.init(
        project=project_name,
        name=run_name,
    )
    main()

import torch
import torch.nn as nn
import torch.optim as optim
import torch.quantization as quant
import torchvision
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import numpy as np
import wandb
import time
import argparse

from data_loading import DataLoaderManager
from nc_metrics import get_NC_statistics
from model_wrappers import ModelWithFeatures, QATWrapper
from models import load_model_from_config
import yaml
from qat import MinMaxObserver


# Load the config
def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)
config = load_config("config.example.yaml")

#Set up modifiable variables from the terminal
parser = argparse.ArgumentParser(description="Train ResNet on CIFAR-10")

# Flags
parser.add_argument("--use_QAT", action="store_true", help="Enable Quantization Aware Training") #if passed, turns on 

# Hyperparameters
parser.add_argument("--epochs", type=int, default=400,
                    help="Number of epochs to train")

parser.add_argument("--lr", type=float, default=0.01,
                    help="Learning rate")

args = parser.parse_args()

print(f"Running with QAT={args.use_QAT}, epochs={args.epochs}, lr={args.lr}")

#We want to be able to grab the penultimate features from ANY model--this allows us to do that


# ----- Training Hyperparameters -----
batch_size = 120
weight_decay = 5e-4
momentum = 0.9
lr = args.lr   # you can grid-search in [1e-4, ~1.78]

# ----- DataLoader (CIFAR-10) -----

'''transform_train = transforms.Compose([
    #transforms.RandomCrop(32, padding=4),
    #transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2023, 0.1994, 0.2010)),
])

transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2023, 0.1994, 0.2010)),
])

trainset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
train_loader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=2)

testset = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
test_loader = torch.utils.data.DataLoader(testset, batch_size=100, shuffle=False, num_workers=2)
dl_manager=DataLoaderManager(config=config)
train_loader, test_loader = dl_manager.get_loaders()'''


train_loader, test_loader = DataLoaderManager(config).get_loaders()

# Experiment set-up
epochs = args.epochs
normalize_features = True  # Seems that this is always beneficial, makes results much more interpretable
#relu_before_penultimate = True  # This also encourages NC to emerge--don't touch it
project_name = "ResNet20_on_CIFAR"
device = torch.device('cuda:3' if torch.cuda.is_available() else 'cpu')



# ====== MODEL ======
'''base_model = torch.hub.load("chenyaofo/pytorch-cifar-models", "cifar10_resnet20", pretrained=False)
model_w_features=ModelWithFeatures(base_model=base_model)'''
model = load_model_from_config(config)
#model=QATWrapper(observer=MinMaxObserver, base_model=model_w_features)
model.to(device)


# ====== TRAIN ======
loss_fn = nn.CrossEntropyLoss()
optimizer=optim.SGD(model.parameters(),
                      lr=lr,
                      momentum=momentum,
                      weight_decay=weight_decay,
                      nesterov=True)


'''lr_scheduler = optim.lr_scheduler.MultiStepLR(
    optimizer,
    milestones=[150, 300, 400],
    gamma=0.1
)'''

lr_scheduler = optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=args.epochs,
    eta_min=1e-5  # final LR (small, not exactly 0)
)




def main():
    start_time = time.time()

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

        metrics = get_NC_statistics(model, train_loader, device)
        metrics["train_loss"]=avg_loss
        wandb.log(metrics, step = ep)
        print(f"{ep} done")
    end_time = time.time()
    total_time = end_time - start_time

    # Convert model if desired
    #if use_qat:
        #model.eval()
        #model.cpu()
        #quant.convert(model, inplace=True)
        #model.to(device)

    wandb.log({"Training Stats / total_training_time_sec": total_time})
    wandb.finish()

if __name__ == "__main__":
    wandb.init(
        project="Working_NC_CIFAR10+ResNet20",
        name=f"ResNet20_QAT{args.use_QAT}",
        config={
            "use_qat": args.use_QAT,
            "learning_rate": lr
        }
    )
    main()

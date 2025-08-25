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
import yaml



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

class ModelWithFeatures(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.base_model = base_model

        old_fc = self.base_model.fc
        in_features, out_features = old_fc.in_features, old_fc.out_features

        # Rebuild the fc without bias
        new_fc = nn.Linear(in_features, out_features, bias=False)
        new_fc.weight.data.copy_(old_fc.weight.data)  # copy weights
        self.base_model.fc = new_fc

    def forward(self, x):
        x = self.base_model.conv1(x)
        x = self.base_model.layer1(x)
        x = self.base_model.layer2(x)
        x = self.base_model.layer3(x)
        x = self.base_model.avgpool(x)
        penultimate = torch.flatten(x, 1)

        relu_penultimate = torch.relu(penultimate)
        logits = self.base_model.fc(relu_penultimate)
        return logits, penultimate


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

'''trainset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
train_loader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=2)

testset = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
test_loader = torch.utils.data.DataLoader(testset, batch_size=100, shuffle=False, num_workers=2)'''
dl_manager=DataLoaderManager(config=config)
train_loader, test_loader = dl_manager.get_loaders()'''


train_loader, test_loader = DataLoaderManager(config).get_loaders()

# Experiment set-up
epochs = args.epochs
normalize_features = True  # Seems that this is always beneficial, makes results much more interpretable
#relu_before_penultimate = True  # This also encourages NC to emerge--don't touch it
project_name = "ResNet20_on_CIFAR"
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')



# ====== MODEL ======
base_model = torch.hub.load("chenyaofo/pytorch-cifar-models", "cifar10_resnet20", pretrained=False)
model=ModelWithFeatures(base_model=base_model)
model.to(device)

# ====== QAT PREP ======
if args.use_QAT:
    model.qconfig = quant.get_default_qat_qconfig('fbgemm')
    quant.prepare_qat(model, inplace=True)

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

def compute_nc_metrics_torch(model, dataloader, device, normalize_feats=True):
    model.eval()
    features, labels = [], []

    with torch.no_grad():
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            _, feats = model(x)   # assumes your forward returns (logits, feats)
            features.append(feats)
            labels.append(y)

    features = torch.cat(features, dim=0)  # [N, D] -- each row of this tensor corresponds to a sample from the batch
    labels = torch.cat(labels, dim=0)      # [N] -- each row is a label for the corresponding sample
    num_classes = len(labels.unique()) 

    # ---- NC1 ----
    # Use raw (unnormalized) features for scatter computation
    feats_for_nc1 = features.clone()
    num_samples=feats_for_nc1.size(0)
    # Within-class scatter Sw
    Sw = torch.zeros((feats_for_nc1.size(1), feats_for_nc1.size(1)), device=device)
    class_means = []
    for c in range(num_classes):
        class_feats = feats_for_nc1[labels == c]
        mean_c = class_feats.mean(dim=0, keepdim=True)
        class_means.append(mean_c.squeeze(0))
        diff = class_feats - mean_c
        Sw += diff.T @ diff
    Sw /= num_samples

    # Between-class scatter Sb
    overall_mean = feats_for_nc1.mean(dim=0, keepdim=True)
    Sb = torch.zeros_like(Sw)
    for c in range(num_classes):
        class_feats = feats_for_nc1[labels == c]
        mean_c = class_means[c].unsqueeze(0)
        diff = mean_c - overall_mean
        Sb += class_feats.size(0) * (diff.T @ diff)
    Sb /= feats_for_nc1.size(0)

    NC1 = torch.trace(Sw) / (torch.trace(Sb) + 1e-8)

    # ---- NC2 ---- For NC2 and 3 we need to center the averages
    class_means = torch.stack(class_means)  # [C, D]
    global_mean = class_means.mean(dim=0, keepdim=True)  # shape [1, D]
    centered_class_means=class_means-global_mean
    normed_centered_means = centered_class_means / (centered_class_means.norm(dim=1, keepdim=True) + 1e-8)
    

    cosine_matrix = normed_centered_means @ normed_centered_means.T  # [C, C]
    offdiag_mask = ~torch.eye(num_classes, dtype=torch.bool, device=device)
    NC2_cosine = cosine_matrix[offdiag_mask].mean()

    # ---- NC3 ----
    # Align class means with classifier weights
    try:
        fc_weights = model.base_model.fc.weight  # if using wrapper
    except AttributeError:
        fc_weights = model.fc.weight  # fallback

    normed_weights = fc_weights / (fc_weights.norm(dim=1, keepdim=True) + 1e-8)
    NC3_cosines = torch.sum(normed_weights * normed_centered_means, dim=1)
    NC3_alignment = NC3_cosines.mean()



    return [{"Neural Collapse / NC1_Variance_Collapse": NC1.item(), "Neural Collapse / NC1_Expected": Expected_NC1}, {"Neural Collapse / NC2_mean_angle": NC2_cosine.item(), "Neural Collapse / Expected NC2": Expected_NC2}, {"Neural Collapse / NC3_alignment": NC3_alignment.item(), "Neural Collapse / Expected NC3": Expected_NC3}]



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

        metrics = compute_nc_metrics_torch(model, train_loader, device, normalize_feats=normalize_features)
        metrics.append({"Training Stats / train_loss": avg_loss})
        for stat in metrics:
            wandb.log(stat, step=ep)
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

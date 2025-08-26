import yaml
import torch.nn as nn
import torch.optim as optim

'''
This script contains helper functions for loading various pieces of the training process
from the config
'''

'''
This function loads the config file into python as a dictionary
'''
def load_config(path): #loads config file from file path
    with open(path, "r") as f:
        return yaml.safe_load(f)



'''
This block of functions loads the loss function, optimizer, and learning rate scheduler
from the config file
'''
def get_loss_function(cfg):
    loss_cfg = cfg['training']['loss_function']
    loss_name = loss_cfg['name']
    loss_params = loss_cfg.get('params', {})
    if not hasattr(nn, loss_name):
        raise ValueError(f"Loss function '{loss_name}' not found in torch.nn")
    loss_class = getattr(nn, loss_name)
    loss_fn = loss_class(**loss_params)
    return loss_fn

def get_optimizer(cfg, model_params):
    opt_cfg = cfg['training']['optimizer']
    opt_name = opt_cfg['name']
    opt_params = opt_cfg.get('params', {})
    if not hasattr(optim, opt_name):
        raise ValueError(f"Optimizer function '{opt_name}' not found in torch.optim")
    opt_class = getattr(optim, opt_name)
    optimizer = opt_class(model_params, **opt_params)
    return optimizer

def get_scheduler(cfg, optimizer):
    sched_cfg = cfg['training'].get('scheduler', None)
    if not sched_cfg:
        return None
    sched_name = sched_cfg['name']
    sched_params = sched_cfg.get('params', {})
    if not hasattr(optim.lr_scheduler, sched_name):
        raise ValueError(f"LR scheduler '{sched_name}' not found in torch.optim.lr_scheduler")
    sched_class = getattr(optim.lr_scheduler, sched_name)
    scheduler = sched_class(optimizer, **sched_params)
    return scheduler


'''This function defines the project and run names for wandb logging based on the config file'''
def get_wandb_names(cfg):
    dataset_cfg=cfg['dataset']
    dataset_active = dataset_cfg['active']
    # Get dataset name or some identifier
    dataset_name = dataset_active
    # If using torchvision dataset (i.e., 'package'), try to parse the class name
    if dataset_active == 'package':
        class_path = dataset_cfg['options']['package'].get('class', '')
        if class_path:
            # ex: class_path is like "torchvision.datasets.CIFAR10"
            dataset_name = class_path.split('.')[-1]  # -> "CIFAR10"
    model_type = cfg['model']['type']



    # Get model name based on model type
    if model_type == 'torchvision':
        model_name = cfg['model']['torchvision']['name']
    elif model_type == 'torchhub':
        model_name = cfg['model']['torchhub']['name']
    elif model_type == 'custom':
        # Maybe use the last part of the path as a model name
        model_name = cfg['model']['custom']['path'].split('.')[-1]
    else:
        model_name = 'unknown_model'

    project_name = f"{dataset_name}_{model_name}"


    # ------ Run name -------

    # Check if QAT is enabled
    qat_enabled = cfg.get('qat', {}).get('apply_qat', False)
    if qat_enabled:
        num_bits = cfg['qat']["num_bits"]
        pretrained = "_pretrained" if cfg['model']['pretrained'] else ""
        weights_only = "_weights_only" if cfg['qat']['weights_only'] else ""
        qat_str = f"QAT_{num_bits}bits{pretrained}{weights_only}"
    else:
        qat_str = "NoQAT"


    # Get optimizer name
    optimizer_name = cfg['training']['optimizer']['name']

    # Get learning rate safely (fallback if missing)
    lr = cfg['training']['optimizer'].get('params', {}).get('lr', 'unknownLR')

    run_name = f"{optimizer_name}_lr{lr}_{qat_str}"

    return project_name, run_name 



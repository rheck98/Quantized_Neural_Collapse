import torch
import torchvision 
import importlib

from model_wrappers import ModelWithFeatures, QATWrapper
from qat import MinMaxObserver


'''
This script loads the desired model based on the config, wraps it in
the ModelWithFeatures wrapper immediately, and if QAT is selected in the 
config than wraps in the QAT wrapper as well.

It is desifned to handle torchvision models, torchhub models, and custom models.
'''
# ---------- Map to unpack observer names as classes -----------
observer_map = {
    "MinMaxObserver": MinMaxObserver
}

def load_model_from_config(cfg):
    model_cfg = cfg["model"] #enter the part of the config corresponding to the models
    model_type = model_cfg["type"]
    pretrained = model_cfg.get("pretrained", False) #default to not using pretrained weights
    
    if model_type == "torchhub":
        name = model_cfg["torchhub"]["name"]
        repo = model_cfg["torchhub"]["repo"]
        model = torch.hub.load(repo, name, pretrained=pretrained)

    elif model_type == "torchvision":
        name = model_cfg["torchvision"]["name"]
        if not hasattr(torchvision.models, name):
            raise ValueError(f"Model '{name}' not found in torchvision.models")
        model_fn = getattr(torchvision.models, name)
        model = model_fn(pretrained=pretrained)

    elif model_type == "custom":
        path = model_cfg["custom"]["path"]
        module_path, class_name = path.rsplit(".", 1)
        module = importlib.import_module(module_path)
        model_class = getattr(module, class_name)
        model = model_class()


    else:
        raise ValueError(f"Unsupported model type: {model_type}")

    # Wrap with ModelWithFeatures for feature extraction and classifier access
    #classifier_name = model_cfg.get("classifier_name", "fc") -- not a bad idea once we expand
    model = ModelWithFeatures(base_model=model)

# ----------- Now we prepare for QAT, if option selected ---------------
    qat_cfg = cfg['qat'] #access QAT settings in config file

    if qat_cfg.get('apply_qat', False):
        observer_cls = observer_map.get(qat_cfg["observer"])
        if observer_cls is None: #not found in map
            raise ValueError(f"Unknown observer: {qat_config['observer']}")
        num_bits = qat_cfg['num_bits']
        weights_only = qat_cfg['weights_only']

        model=QATWrapper(observer=observer_cls, base_model=model, num_bits=num_bits, weights_only=weights_only)

    return model

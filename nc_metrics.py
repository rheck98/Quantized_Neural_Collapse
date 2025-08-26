import torch
import torch.nn as nn
import torch.optim as optim
import torch.quantization as quant
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import numpy as np
import wandb
import time
import argparse


#Helper functions

def normalized_matrix_comp(A: torch.Tensor, B: torch.Tensor ,norm="fro") -> float:
    '''Compares A/||A|| to B/||B|| in the ||.|| matrix norm'''
    A_norm=torch.norm(A, p=norm)
    B_norm=torch.norm(B, p=norm)
    A_normalized = A / (A_norm + 1e-12)  # add small epsilon to avoid div by zero
    B_normalized = B / (B_norm + 1e-12)
    return torch.norm(A_normalized-B_normalized, p=norm).item()

def nn_predictor(features: torch.Tensor, class_means: torch.Tensor) -> torch.Tensor:
    '''Predicts the output of features based on nearest neighbor rounding to class means
       Note here that mapping the features via the final layer classifier is the same as
       mapping the original data point via the model'''
    features_exp = features.unsqueeze(1)          # [N, 1, D], needed for broadcast
    class_means_exp = class_means.unsqueeze(0)    # [1, C, D], needed for broadcast
    dists = torch.sum((features_exp - class_means_exp) ** 2, dim=2)  # [N, C]
    preds = torch.argmin(dists, dim=1)  # [N]
    return preds


def get_NC_statistics(model, dataloader, device):

    model.eval() #we need to evaluate the model on the training points to collect NC stats
    features, labels, model_preds= [], [], [] #the NC stats depend on the last layer features, we need the labels for training loss

    with torch.no_grad():
        for x, y in dataloader:
            x,y=x.to(device), y.to(device) #do computations on the GPU, if available
            logits, feats = model(x) #this assumes that the forward returns (logits, featuress)--this is built into the wrapper defined in NCmodel.py
            features.append(feats)
            labels.append(y)
            prediction=torch.argmax(logits, dim=1)
            model_preds.append(prediction)

        features = torch.cat(features, dim=0)  # [N, D] -- each row of this tensor corresponds to a sample from the batch
        labels = torch.cat(labels, dim=0)      # [N] -- each row is a label for the corresponding sample
        model_preds=torch.cat(model_preds)
        num_classes = len(labels.unique()) 
        
        #We will need the class means--both normalized and not normalized, later on, so we calculate them up front
        
        
        # ----- NC1 ----- Use metric from https://proceedings.mlr.press/v202/tirer23a
        
        feats_for_NC1=features.clone()
        num_samples=feats_for_NC1.size(0)
        global_mean=feats_for_NC1.mean(dim=0, keepdim=True)
        
        class_means=[] #we need these later as well
        #pre-allocate memory for covariance matrices
        S_w=torch.zeros((feats_for_NC1.size(1), feats_for_NC1.size(1)), device=device) #within-class scatter
        S_b = torch.zeros_like(S_w) #Between-class scatter
        for c in range(num_classes):
            class_features=feats_for_NC1[labels==c]
            class_size=class_features.size(0) #this is the size of the class
            #labels==c returns a boolean mask tensor that tells us exactly which indices correspond to class c
            class_mean=class_features.mean(dim=0, keepdim=True)
            #we take the average over all of the rows in the tensor (i.e. over samples)
            #keepdim=True means that the output will ba e [1,D], not [D]
            class_means.append(class_mean)
        
            #while in the loop, compute within-class scatter Sw
            centered_class_features=class_features-class_mean #uses broadcasting
            #we compute Sw, which captures the within-class variance
            S_w += centered_class_features.T @ centered_class_features
            #this adds a [D,D] matrix, the (i,j) entry of which is the inner product of samples i and j in class c, centered
        
            #Now we compute between-class scatter S_b
            centered_class_mean=class_mean-global_mean
            S_b += class_size * (centered_class_mean.T @ centered_class_mean)
            #weighting essential if classes not balanced
        #normalize by dividing by number of samples
        S_w/= num_samples
        S_b /= num_samples 
        
        #Now we can compute the NC1 metric from the paper
        NC1 = (torch.trace(S_w)/(torch.trace(S_b)+1e-8)).item() #needed for numerical stability
        
        #Might also be interesting to look at S_w and S_b themselves, to see if there is any difference between QAT/noQAT
        
        winvariance=torch.trace(S_w).item()
        btwnvariance=torch.trace(S_b).item()
        
        # Center class means
        class_means = torch.cat(class_means, dim=0)
        centered_class_means = class_means - global_mean  # [C, D]
        normalized_class_means = torch.nn.functional.normalize(centered_class_means, dim=1)  # [C, D]
        
        #Compute the gram matrix of the class means
        G=normalized_class_means @ normalized_class_means.T
        
        #During collapse, we should see convergence to the simplex ETF, so we define the target matrix
        off_diag_val = -1 / (num_classes - 1)
        ETF_target = torch.full_like(G, off_diag_val)
        ETF_target.fill_diagonal_(1.0)
        ETF_target=ETF_target*(np.sqrt(num_classes-1)/num_classes) #designed to have Frobenius norm 1
        
        #We can now calculate NC2, which measures convergence of the Gram matrix to the ETF in the Frobenius norm
        NC2=normalized_matrix_comp(G, ETF_target)
        
        #For NC3 and NC4 we need the weights for the classifier 
        try:
            fc_weights = model.classifier.weight  # assumes using ModelWithFeatures wrapper
        except AttributeError:
            raise RuntimeError("classifier weights not found: model.classifier.weight does not exist. Did you forget to wrap the model with ModelWithFeatures?")
        
        #For NC3 we need to classify the (normalized, centered) class means and compare to the simplex 
        means_classified=fc_weights @ normalized_class_means.T

        NC3=normalized_matrix_comp(means_classified, ETF_target)
        
        #NC4 measures how close the classifier is to nearest neighbor prediction
        
        NN_predictions=nn_predictor(features, class_means) #[N] tensor containing the nearest neighbor predictions
        
        agreement= (NN_predictions == model_preds)
        
        NC4 = agreement.float().mean().item()
    
    return {"NC1_Variance_Collapse": NC1, "WinVariance": winvariance, "BtwnVariance": btwnvariance, "NC2_ETF_ClassMeans": NC2, "NC3_self_duality": NC3,  "NC4_NNPred": NC4}


    #TODO: add a version that works for quantized structure as well--may not use wrapper
    #When scaling up to use other models, may make sense to turn this into a class and pass the base model so that we can access the weights more easily


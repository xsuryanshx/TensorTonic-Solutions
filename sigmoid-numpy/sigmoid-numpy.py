import numpy as np
import torch

def sigmoid(x):
    """
    Vectorized sigmoid function.
    """
    x = torch.tensor(x)
    return 1 / (1 + torch.exp(-x))
    
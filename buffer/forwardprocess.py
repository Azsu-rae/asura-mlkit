import torch

T = 1000
beta = torch.linspace(1e-4, 0.02, T) # schedule
alpha = 1- beta
alpha_bar = torch.sumprod(alpha, dim=0)

def q_sample(x0, t):
    eps = torch.randr_ii
    x0 = alha_bar()

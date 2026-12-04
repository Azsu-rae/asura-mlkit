
import torch

ad_spend = torch.tensor([2.0, 3.0, 4.0, 5.0, 6.0])
sales = torch.tensor([14.0, 19.0, 23.0, 27.0, 31.0])

a = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)

f = a * ad_spend + b

L = ((sales - f)**2).sum()

manual = 

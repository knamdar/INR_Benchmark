import torch
import torch.nn as nn

class MySine(nn.Linear):
    def reset_parameters(self):
        super().reset_parameters()

m = MySine(2, 256)
print(m.bias.std())

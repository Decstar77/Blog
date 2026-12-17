import torch
import torch.nn as nn
import math
from enum import Enum

class Action(Enum):
    NoOp = 0
    Fire = 1



class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()
        self.net = nn.Sequential( 
            nn.Linear(3 + 3, 3),
            nn.Softmax(dim=-1)
        )

    def forward(self, x):
        return self.net(x)

actions1 = torch.tensor([1, 0, 0], dtype=torch.float32)
actions2 = torch.tensor([1, 1, 0], dtype=torch.float32)
actions3 = torch.tensor([1, 1, 1], dtype=torch.float32)
actions4 = torch.tensor([0, 1, 1], dtype=torch.float32)
actions5 = torch.tensor([0, 0, 1], dtype=torch.float32)

rewards1 = torch.tensor([0, 0, 1], dtype=torch.float32)
rewards2 = torch.tensor([0, 0, 1], dtype=torch.float32)
rewards3 = torch.tensor([0, 0, 1], dtype=torch.float32)
rewards4 = torch.tensor([0, 0, 0], dtype=torch.float32)
rewards5 = torch.tensor([0, 0, 0], dtype=torch.float32)

actions = torch.stack([actions1, actions2, actions3, actions4, actions5])
rewards = torch.stack([rewards1, rewards2, rewards3, rewards4, rewards5])  # [5, 3]
total_rewards = rewards.sum(dim=-1)  # [1., 1., 1., 0., 0.]

print(total_rewards)
logits = nn.Parameter(torch.zeros(3))
optimizer = torch.optim.Adam([logits], lr=0.1)

# for _ in range(200):
props = torch.softmax(logits, dim=-1)
selected_action = (actions * props).sum(dim=-1)
loss = nn.functional.mse_loss(selected_action, total_rewards)
print(selected_action)















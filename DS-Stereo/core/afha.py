import torch
import torch.nn as nn
import torch.nn.functional as F
from core.submodule import *

class Upsample(nn.Module):
    def __init__(self, n_feat):
        super(Upsample, self).__init__()
        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat * 4, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.PixelShuffle(2))
    def forward(self, x):
        return self.body(x)

class AFHA(nn.Module):
    def __init__(self, dim_l, dim_s):
        super(AFHA, self).__init__()
        self.c1 = dim_l
        self.c2 = dim_s
 
        self.avg_l = nn.AdaptiveAvgPool2d((1,1))
        self.avg_s = nn.AdaptiveAvgPool2d((1,1))
       
        self.fc_l = nn.Conv2d(self.c1, self.c1, kernel_size=1)
        self.fc_s = nn.Conv2d(self.c2, self.c2, kernel_size=1)
        self.upsample1 = Upsample(1)
        self.conv_l = nn.Conv2d(1, 1, kernel_size=3, stride=1, padding=1)
        self.conv_s = nn.Conv2d(1, 1, kernel_size=3, stride=1, padding=1)
        
        self.combin = nn.Conv2d(self.c1+self.c2, self.c1+self.c2, kernel_size=1)
        self.sigmoid = nn.Sigmoid()
        
        self.upsample2 = Upsample(self.c2)
        self.conv_out_l = nn.Conv2d(self.c1, self.c1, kernel_size=3, padding=1, stride=1)
        self.conv_out_s = nn.Conv2d(self.c2, self.c1, kernel_size=3, padding=1, stride=1)
        
    def forward(self, x_l, x_s):
        b, _, h, w = x_l.shape
        
        avg_l = self.fc_l(self.avg_l(x_l))#b, c1, 1, 1
        max_l, _ = torch.max(x_l, dim=1, keepdim=True)
        max_l = self.conv_l(max_l)#b, 1, h, w
        avg_s = self.fc_s(self.avg_s(x_s))#b, c2, 1, 1
        max_s, _ = torch.max(x_s, dim=1, keepdim=True)
        max_s = self.conv_s(self.upsample1(max_s))#b, 1, h, w
        
        temple1 = torch.randn(b, self.c1, h, w)
        temple2 = torch.randn(b, self.c2, h, w)
        weight_l = avg_l.expand_as(temple1) + max_l.expand_as(temple1)
        weight_s = avg_s.expand_as(temple2) + max_s.expand_as(temple2)
        
        combin = self.combin(torch.cat((weight_l, weight_s), dim=1))#b, c1+c2, h, w
        weight = self.sigmoid(combin)#b, c1+c2, h, w
        split = torch.split(weight, [self.c1, self.c2], dim=1)
        weight_l = split[0]
        weight_s = split[1]
        x_l = self.conv_out_l(weight_l*x_l)
        x_s = self.conv_out_s(weight_s*self.upsample2(x_s))
        x = x_l + x_s
        
        return x

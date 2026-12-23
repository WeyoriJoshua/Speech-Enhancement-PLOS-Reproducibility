import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBlock(nn.Module):
    def __init__(self,i,o):
        super().__init__(); self.net=nn.Sequential(nn.Conv2d(i,o,3,padding=1,bias=False),nn.BatchNorm2d(o),nn.ReLU(inplace=True),nn.Conv2d(o,o,3,padding=1,bias=False),nn.BatchNorm2d(o),nn.ReLU(inplace=True))
    def forward(self,x): return self.net(x)

class MagnitudeUNet(nn.Module):
    def __init__(self,base_channels=16,depth=4):
        super().__init__(); ch=[base_channels*(2**i) for i in range(depth)]
        self.enc=nn.ModuleList(); i=1
        for o in ch: self.enc.append(ConvBlock(i,o)); i=o
        self.pool=nn.MaxPool2d(2); self.bottleneck=ConvBlock(ch[-1],ch[-1]*2)
        self.up=nn.ModuleList(); self.dec=nn.ModuleList(); i=ch[-1]*2
        for o in reversed(ch): self.up.append(nn.Conv2d(i,o,1)); self.dec.append(ConvBlock(o*2,o)); i=o
        self.out=nn.Conv2d(ch[0],1,1)
    def forward(self,noisy_mag):
        x=torch.log1p(noisy_mag).unsqueeze(1); skips=[]
        for e in self.enc: x=e(x); skips.append(x); x=self.pool(x)
        x=self.bottleneck(x)
        for up,dec,skip in zip(self.up,self.dec,reversed(skips)):
            x=F.interpolate(x,size=skip.shape[-2:],mode='bilinear',align_corners=False); x=up(x); x=dec(torch.cat([x,skip],1))
        mask=torch.sigmoid(self.out(x)).squeeze(1)
        return mask*noisy_mag,mask

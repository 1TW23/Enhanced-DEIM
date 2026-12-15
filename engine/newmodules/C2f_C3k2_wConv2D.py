import torch
from torch import nn
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.utils import _pair
# from ultralytics.nn.modules import Bottleneck, C2f
# from ultralytics.nn.modules.block import C3k
# from ultralytics.nn.modules.conv import autopad
# wConv2d(in_channels, out_channels, kernel_size = 1, den = [])
# wConv2d(in_channels, out_channels, kernel_size = 3, den = [0.7])
# wConv2d(in_channels, out_channels, kernel_size = 5, den= [0.2, 0.8])
__all__ = ['C2f_wConv','C3k2_wConv']
class wConv2D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, den=[0.7], stride=1, padding=1, groups=1, dilation=1, bias=False):
        super(wConv2D, self).__init__()
        self.stride = _pair(stride)
        self.kernel_size = _pair(kernel_size)
        self.padding = autopad(self.kernel_size, d=dilation)
        self.groups = groups
        self.dilation = _pair(dilation)
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels // groups, *self.kernel_size))
        nn.init.kaiming_normal_(self.weight, mode='fan_out', nonlinearity='relu')
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None

        device = torch.device('cpu')
        self.register_buffer('alfa', torch.cat([torch.tensor(den, device=device),torch.tensor([1.0], device=device),torch.flip(torch.tensor(den, device=device), dims=[0])]))
        self.register_buffer('Phi', torch.outer(self.alfa, self.alfa))

        if self.Phi.shape != self.kernel_size:
            raise ValueError(f"Phi shape {self.Phi.shape} must match kernel size {self.kernel_size}")

    def forward(self, x):
        Phi = self.Phi.to(x.device)
        weight_Phi = self.weight * Phi
        return F.conv2d(x, weight_Phi, bias=self.bias, stride=self.stride, padding=self.padding, groups=self.groups, dilation=self.dilation)

class Bottleneck_wConv(Bottleneck):
    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), den=None, e=0.5):
        super().__init__(c1, c2, shortcut, g, k, e)
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = wConv2D(c1, c_, k[0], den, padding=k[0] // 2)
        self.cv2 = wConv2D(c_, c2, k[1], den, padding=k[0] // 2)

class C2f_wConv(C2f):
    def __init__(self, c1, c2, n=1, den=[0.7], shortcut=False, g=1, e=0.5):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(Bottleneck_wConv(self.c, self.c, shortcut=shortcut, g=g, den=den, e=e) for _ in range(n))
class C3k2_wConv(C2f_wConv):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1,den=[0.7], c3k=False, e=0.5, g=1, shortcut=True):
        """Initializes the C3k2 module, a faster CSP Bottleneck with 2 convolutions and optional C3k blocks."""
        super().__init__(c1, c2, n, den,shortcut, g, e)
        self.m = nn.ModuleList(
            C3k(self.c, self.c, 2, shortcut, g) if c3k else Bottleneck_wConv(self.c, self.c, shortcut=shortcut, g=g, den=den, e=e) for _ in range(n)
        )

# 输入 N C H W,  输出 N C H W
if __name__ == '__main__':
    block =C3k2_wConv(32,64).cuda()
    input = torch.rand(1, 32, 64, 64).cuda()
    output = block(input)
    print("input.shape:", input.shape)
    print("output.shape:",output.shape)

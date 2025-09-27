from typing import Literal
from networkx import local_constraint
import torch
from torch import nn, Tensor
from torch.nn import functional as F

from pytorch_msssim import MS_SSIM
from models.filters import BilateralFilter, Gradient
from models.models import FuseInput, FuseOutput
########## 修改了CC相关系数改成了余弦相似度，修改了融合损失中，L_In和L_piexl均保留了平均值
class AELoss(nn.Module):
    def __init__(self, lamda: float = 100):
        super().__init__()
        self.lamda = lamda
        self.ms_ssim = MS_SSIM(data_range=1., channel=1)
    def psnr(self, x: Tensor, y: Tensor) -> Tensor:
        if len(y.shape) == 3:
            y = y.unsqueeze(1)
        mse = F.mse_loss(x, y)
        psnr = 20 * torch.log10(1.0 / torch.sqrt(mse))
        return psnr  
    def pixel(self, x: Tensor, y: Tensor):
        if len(y.shape) == 3:
            y = y.unsqueeze(1)
        return F.l1_loss(x, y)

    def ssim(self, x: Tensor, y: Tensor) -> Tensor:
        if len(y.shape) == 3:
            y = y.unsqueeze(1)
        return 1 - self.ms_ssim(x, y)

    def forward(self, inputs: Tensor, outputs: Tensor):
        # l_pixel = self.pixel(inputs, outputs)
        l_ssim = self.ssim(inputs, outputs)
        l_psnr = self.psnr(inputs,outputs)
        return l_psnr + self.lamda * l_ssim


class ALL_Loss(nn.Module):
    def __init__(self, alpha: float =0.85, lamda:float = 100,mu: float = 0.15,betas: tuple = (1.2,4.5, 1)):
        super().__init__()
        self.alpha = alpha
        self.mu = mu
        self.lamda = lamda
        self.betas = betas

        self.bila = BilateralFilter()
        self.grad = Gradient()
        self.ssim = MS_SSIM(data_range=1.0, channel=1)
        self.aeloss = AELoss(self.lamda)

    def intensity_loss(self, vi: Tensor, ir: Tensor, fu: Tensor):
        if len(fu.shape) == 3:
            fu = fu.unsqueeze(1)
        return F.l1_loss(fu, (vi + ir) / 2)

    def grad_loss(self, vi: Tensor, ir: Tensor, fu: Tensor):
        if len(fu.shape) == 3:
            fu = fu.unsqueeze(1)
        return F.l1_loss(self.grad(fu), torch.max(self.grad(self.bila(ir)), self.grad(vi)))

    def ssim_loss(self, vi: Tensor, ir: Tensor, fu: Tensor) -> Tensor:
        if len(fu.shape) == 3:
            fu = fu.unsqueeze(1)
        return 1 - 0.5 * (self.ssim(fu, vi) + self.ssim(fu, ir))

    def local_contrast(self, image: Tensor, kernel_size: int = 3) -> Tensor:
        mean_filter = torch.ones(1, 1, kernel_size, kernel_size) / (kernel_size ** 2)
        if image.is_cuda:
            mean_filter = mean_filter.cuda()
        local_mean = F.conv2d(image, mean_filter, padding=kernel_size // 2)
        local_contrast = torch.abs(image - local_mean)
        return local_contrast

    def contrast_loss(self, vi: Tensor, ir: Tensor, fu: Tensor) -> Tensor:
        if len(fu.shape) == 3:
            fu = fu.unsqueeze(1)

        contrast_vi = self.local_contrast(vi)
        contrast_ir = self.local_contrast(ir)
        contrast_fu = self.local_contrast(fu)

        return F.l1_loss(contrast_fu, torch.max(contrast_vi, contrast_ir))

    def fu_loss(self, vi: Tensor, ir: Tensor, fu: Tensor) -> Tensor:
        if len(fu.shape) == 3:
            fu = fu.unsqueeze(1)
        l_pixel = F.l1_loss(fu, (vi + ir ) / 2)
        l_intensity = self.intensity_loss(vi, ir, fu)
        l_contrast = self.contrast_loss(vi, ir, fu)
        l_ssim = self.ssim_loss(vi, ir, fu)
        l_grad = self.grad_loss(vi, ir, fu)
        return l_pixel \
             + self.betas[0] * l_intensity \
             + self.betas[1] * l_grad \
             + self.betas[2] * l_ssim
        # return l_pixel \
        #     + self.betas[0] * l_intensity \
        #     + self.betas[1] * l_contrast \
        #     + self.betas[2] * l_ssim
    
    def feature_loss(self, c_v: Tensor, c_i: Tensor, p_v: Tensor, p_i: Tensor) -> Tensor:
        """
        使用余弦相似度计算特征损失。
        f_comm: 通用特征的相似度损失
        f_priv: 私有特征的相似度损失
        """
        # 计算通用特征的余弦相似度
        f_comm_cos = F.cosine_similarity(c_v, c_i, dim=1)
        # 损失定义为 1 - 余弦相似度，确保相似度高时损失低
        f_comm = (1 - f_comm_cos).abs().mean()

        # 计算私有特征的余弦相似度
        f_priv_cos = F.cosine_similarity(p_i, p_v, dim=1)
        f_priv = (1 - f_priv_cos).abs().mean()

        return f_comm + f_priv

    def forward(self, inputs: FuseInput, outputs: FuseOutput) -> Tensor:
        vi = inputs.vi / 2 + 0.5
        ir = inputs.ir / 2 + 0.5

        fu = outputs.fusion / 2 + 0.5
        r_vi = outputs.vi_reconstruction / 2 + 0.5
        r_ir = outputs.ir_reconstruction / 2 + 0.5

        loss_ae = self.aeloss(vi, r_vi) \
                + self.aeloss(ir, r_ir)

        loss_feature = self.feature_loss(
                    outputs.vi_feature_commom, outputs.ir_feature_common,
                    outputs.vi_feature_private, outputs.ir_feature_private
                )

        loss_fuse = self.fu_loss(vi, ir, fu)
        return loss_ae + self.mu * loss_feature + self.alpha * loss_fuse

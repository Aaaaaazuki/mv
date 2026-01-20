import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class FlexibleMultiViewAlignment(nn.Module):
    """
    灵活的多视图锚点对齐模块
    支持不同数量、不同维度、索引不对应的情况
    """
    def __init__(self, dim_v1, dim_v2, dim_common=128, use_sinkhorn=True):
        super().__init__()
        self.proj_v1 = nn.Sequential(
            nn.Linear(dim_v1, dim_common),
            nn.ReLU(),
            nn.Linear(dim_common, dim_common)
        )
        self.proj_v2 = nn.Sequential(
            nn.Linear(dim_v2, dim_common),
            nn.ReLU(),
            nn.Linear(dim_common, dim_common)
        )
        self.use_sinkhorn = use_sinkhorn
        self.dim_common = dim_common
    
    def sinkhorn(self, sim, n_iter=10, eps=0.05):
        """可微分软匹配"""
        sim = sim / eps
        for _ in range(n_iter):
            sim = sim - torch.logsumexp(sim, dim=1, keepdim=True)
            sim = sim - torch.logsumexp(sim, dim=0, keepdim=True)
        return torch.exp(sim)
    
    def hungarian_matching(self, z1, z2):
        """硬匹配（不可微，用于推理）"""
        from scipy.optimize import linear_sum_assignment
        
        z1_np = F.normalize(z1, dim=1).detach().cpu().numpy()
        z2_np = F.normalize(z2, dim=1).detach().cpu().numpy()
        cost = 1 - z1_np @ z2_np.T
        
        row_ind, col_ind = linear_sum_assignment(cost)
        return row_ind, col_ind
    
    def forward(self, anchors_v1, anchors_v2):
        """
        anchors_v1: (n1, dim_v1)
        anchors_v2: (n2, dim_v2)
        n1 和 n2 可以不同
        """
        z1 = self.proj_v1(anchors_v1)
        z2 = self.proj_v2(anchors_v2)
        
        z1_norm = F.normalize(z1, dim=1)
        z2_norm = F.normalize(z2, dim=1)
        
        # 相似度矩阵
        sim = torch.mm(z1_norm, z2_norm.t())
        
        if self.use_sinkhorn:
            # 软匹配（可微分）
            P = self.sinkhorn(sim)
            # 对齐损失：最大化匹配对的相似度
            loss = -torch.sum(P * sim)
        else:
            # 硬匹配 + InfoNCE
            n = min(z1.size(0), z2.size(0))
            labels = torch.arange(n, device=z1.device)
            loss = F.cross_entropy(sim[:n, :n], labels)
        
        return loss, z1, z2, sim
    
    def get_aligned_features(self, anchors_v1, anchors_v2):
        """获取对齐后的特征（推理用）"""
        with torch.no_grad():
            z1 = self.proj_v1(anchors_v1)
            z2 = self.proj_v2(anchors_v2)
            
            row_ind, col_ind = self.hungarian_matching(z1, z2)
            
            # 返回对齐后的特征
            z1_aligned = z1[row_ind]
            z2_aligned = z2[col_ind]
            
            return z1_aligned, z2_aligned, (row_ind, col_ind)


if __name__ == "__main__":
    # 模拟数据：两个视图，锚点数量和维度都不同
    n1, n2 = 50, 60  # 不同数量
    dim_v1, dim_v2 = 256, 512  # 不同维度
    
    anchors_v1 = torch.randn(n1, dim_v1)
    anchors_v2 = torch.randn(n2, dim_v2)
    
    model = FlexibleMultiViewAlignment(dim_v1, dim_v2, dim_common=128)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    
    # 训练
    for epoch in range(100):
        loss, z1, z2, sim = model(anchors_v1, anchors_v2)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if epoch % 20 == 0:
            print(f"Epoch {epoch}, Loss: {loss.item():.4f}")
    
    # 获取对齐后的特征
    z1_aligned, z2_aligned, matching = model.get_aligned_features(anchors_v1, anchors_v2)
    print(f"对齐后特征维度: {z1_aligned.shape}, {z2_aligned.shape}")
    print(f"匹配关系: v1[{matching[0][:5]}...] <-> v2[{matching[1][:5]}...]")

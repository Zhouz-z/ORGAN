
import math
import torch
import torch.nn.functional as F

from typing import Dict, List, Tuple, Optional, Union
import time
# 全局配置
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class Vertebrae(object):
    """椎体节点类:精简属性,纯PyTorch张量,无冗余方法"""
    def __init__(self, 
                 label: int=0, 
                 keypoints: Optional[torch.Tensor]=None, 
                 score: float=1.0, 
                 visible: bool=True,
                 feature: Optional[torch.Tensor]=None,
                 image: Optional[torch.Tensor]=None):
        # self.device = keypoints.device if keypoints is not None else DEVICE
        if label>-1:
            self.label = label
        elif feature is not None and len(feature)>0:
            self.label = torch.argmax(feature).item()
        else:
            self.label = 0
        self.keypoints = keypoints.reshape(-1, 2) if torch.is_tensor(keypoints) else torch.tensor(keypoints, dtype=torch.float32).reshape(-1, 2)
        self.score = score
        self.visible = visible             
        if feature is None or len(feature)<1:
            self.feature = torch.zeros((28), dtype=torch.float32)
            self.feature[label] = 1.0
        else:
            self.feature = feature     
        self.image = None
        if image is not None:
            self.set_image(image)

    def set_image(self, image, size=(64, 64)):
        """
        合并版图像预处理（替代原SetImage+_process_image）
        功能:输入图像 → 张量转换 → 正方形填充 → 尺寸调整 → 存储
        :param image: 支持numpy数组/PyTorch张量,格式HWC/CHW均可
        :param size: 目标尺寸,默认(64,64)
        """
        # 步骤1:统一转换为PyTorch张量 [C, H, W]
        if not torch.is_tensor(image):
            # numpy数组:HWC → CHW,转张量
            image = torch.as_tensor(image, dtype=torch.float32, device=self.device)
            if image.ndim == 3:
                image = image.permute(2, 0, 1)  # HWC → CHW
            elif image.ndim == 2:
                image = image.unsqueeze(0)  # [H,W] → [1,H,W]
        else:
            # 已有张量:确保是CHW格式
            # image = image.to(self.device, torch.float32)
            if image.ndim == 3 and image.shape[0] not in [1, 3]:
                image = image.permute(2, 0, 1)  # 处理误输入的HWC张量
        
        # 步骤2:填充为正方形（仅当H≠W时）
        h, w = image.shape[-2], image.shape[-1]
        if h != w:
            max_side = max(h, w)
            pad_h = (max_side - h) // 2
            pad_w = (max_side - w) // 2
            # 计算上下左右填充量（PyTorch pad顺序:左、右、上、下）
            padding = (pad_w, max_side - w - pad_w, pad_h, max_side - h - pad_h)
            image = F.pad(image, padding, mode='constant', value=0)
        
        # 步骤3:调整到目标尺寸（仅当尺寸不一致时）
        if image.shape[-2:] != size:
            # 批量维度适配 + 插值 + 移除批量维度
            image = F.interpolate(
                image.unsqueeze(0), 
                size=size, 
                mode='bicubic', 
                align_corners=False
            ).squeeze(0)
        
        # 最终存储:确保是[C, H, W]格式的张量
        self.image = image

    @property
    def bbox(self):
        """计算xyxy格式bbox（纯PyTorch）"""
        kpts = self.keypoints.reshape(-1, 2)    
        min_xy = torch.min(kpts, dim=0)[0]
        max_xy = torch.max(kpts, dim=0)[0]
        return torch.cat([min_xy, max_xy])

    def get_bbox(self, mode="xyxy"):
        """多格式bbox转换（纯PyTorch）"""
        box_xyxy = self.bbox
        if mode == "tlwh":
            tl = box_xyxy[:2]
            wh = box_xyxy[2:] - box_xyxy[:2]
            return torch.cat([tl, wh])
        elif mode == "xywh":
            center = (box_xyxy[:2] + box_xyxy[2:]) / 2
            wh = box_xyxy[2:] - box_xyxy[:2]
            return torch.cat([center, wh])
        return box_xyxy

    @property
    def polygon_area(self):
        """多边形面积（纯PyTorch）"""
        A = torch.tensor(0.0, dtype=torch.float32)
        pt1 = self.keypoints[-1]
        for pt2 in self.keypoints:
            A += (pt1[1] * pt2[0] - pt1[0] * pt2[1])
            pt1 = pt2
        return torch.abs(A) / 2

    @property
    def bbox_area(self):
        """bbox面积（纯PyTorch）"""
        box = self.bbox
        return (box[2] - box[0]) * (box[3] - box[1])    

    @property
    def centroid(self):
        """质心计算（纯PyTorch）"""
        points = self.keypoints
        if not points.is_floating_point():
            points = points.float()
        previous = torch.roll(points, shifts=1, dims=0)
        cross = previous[:, 0] * points[:, 1] - points[:, 0] * previous[:, 1]
        twice_signed_area = cross.sum()
        eps = torch.finfo(points.dtype).eps
        if torch.abs(twice_signed_area) <= eps:
            return points.mean(dim=0)
        cx = ((previous[:, 0] + points[:, 0]) * cross).sum()
        cy = ((previous[:, 1] + points[:, 1]) * cross).sum()
        return torch.stack([cx, cy]) / (3 * twice_signed_area)

    @property
    def AnteriorHeight(self):
        """前高（纯PyTorch）"""
        x1, y1 = self.keypoints[0]  
        x2, y2 = self.keypoints[-1]         
        return torch.sqrt((x2 - x1)**2 + (y2 - y1)**2)

    @property
    def MiddleHeight(self):
        """中高（纯PyTorch）"""
        x1, y1 = self.keypoints[1]  
        x2, y2 = self.keypoints[-2]         
        return torch.sqrt((x2 - x1)**2 + (y2 - y1)**2)
    
    @property
    def PosteriorHeight(self):
        """后高（纯PyTorch）"""
        x1, y1 = self.keypoints[2]  
        x2, y2 = self.keypoints[-3]         
        return torch.sqrt((x2 - x1)**2 + (y2 - y1)**2)    

    @property
    def AverageHeight(self):              
        """平均高度（纯PyTorch）"""
        return (self.AnteriorHeight + self.PosteriorHeight) / 2

    @property
    def edges(self): 
        """返回多边形的边坐标列表 [x1,y1,x2,y2,...]"""
        edges = []
        num_vertices = len(self.keypoints)
        if num_vertices < 2:
            return edges
        # 边：(x1,y1,x2,y2)，最后一条边连接最后一个顶点和第一个顶点
        v1 = self.keypoints  # [N, 2]
        v2 = torch.roll(self.keypoints, shifts=-1, dims=0)  # [N, 2]
        edges = torch.cat([v1, v2], dim=1)  # [N, 4] → [x1,y1,x2,y2]
        return edges

    def Contains(self, pt_in=torch.tensor([0.0, 0.0], device=DEVICE)):
        """
        点是否在多边形内（纯PyTorch张量并行版）
        核心优化：移除Python循环，全张量向量化运算，利用GPU/CPU并行加速
        """
        # 步骤1：输入标准化（确保张量维度/类型/设备一致）
        pt_in = pt_in.to(torch.float32).flatten()
        x, y = pt_in[0], pt_in[1]
        num_vertices = len(self.keypoints)
        
        # 边界情况：无效多边形（顶点数<3）
        if num_vertices < 3:
            return False
        
        # 步骤2：预取边张量（x1,y1,x2,y2）[N,4]
        edges = self.edges  # [N,4]，预计算缓存
        
        # 步骤3：批量判断「点在顶点上」（替代循环中的顶点判断）
        # vertices: [N,2]，pt_in: [2,] → 广播比较 [N,2]
        vertex_match = torch.isclose(self.keypoints, pt_in.unsqueeze(0)).all(dim=1)
        if torch.any(vertex_match):
            return True
        
        # 步骤4：批量提取边的坐标（全张量，无循环）
        x1 = edges[:, 0]  # [N,]
        y1 = edges[:, 1]  # [N,]
        x2 = edges[:, 2]  # [N,]
        y2 = edges[:, 3]  # [N,]
        
        # 步骤5：批量判断「跨边检测」（(y2>y) != (y1>y)）
        y2_gt_y = (y2 > y)  # [N,]
        y1_gt_y = (y1 > y)  # [N,]
        cross_edge_mask = (y2_gt_y != y1_gt_y)  # [N,] → 仅处理跨边的边
        
        # 步骤6：仅对跨边的边计算交点（减少计算量）
        if torch.any(cross_edge_mask):
            # 提取跨边的边坐标
            x1_cross = x1[cross_edge_mask]
            y1_cross = y1[cross_edge_mask]
            x2_cross = x2[cross_edge_mask]
            y2_cross = y2[cross_edge_mask]
            
            # 批量计算交点x3（替代循环中的标量计算）
            numerator = (y - y2_cross) * (x1_cross - x2_cross)
            denominator = (y1_cross - y2_cross) + torch.finfo(torch.float32).eps
            x3 = x2_cross + numerator / denominator  # [M,] M≤N
            
            # 步骤7：批量判断「点在边上」（x == x3）
            on_edge_mask = torch.isclose(x, x3)
            if torch.any(on_edge_mask):
                return True
            
            # 步骤8：批量统计跨边且x < x3的次数（替代result = ~result）
            cross_count = torch.sum(x < x3)  # 统计满足条件的边数
            # 奇数=在内部，偶数=在外部
            is_inside = (cross_count % 2) == 1
        else:
            is_inside = False
        
        return is_inside

    def IOU(self, bbox):
        """IOU计算（调用纯PyTorch版）"""
        return IOU(self.bbox, bbox, iou_type="iou")

    def Move(self, value=[0, 0]):
        """平移关键点（纯PyTorch）"""
        value = torch.as_tensor(value, dtype=torch.float32, device=self.device)
        self.keypoints += value

    def Resize(self, value):
        """缩放关键点（纯PyTorch）"""
        # value = torch.as_tensor(value, dtype=torch.float32, device=self.device)
        self.keypoints[:, 0] *= value[0]
        self.keypoints[:, 1] *= value[1]   

class SimCalculaor(torch.nn.Module):
    """
    相似度（SIM）计算类（手动实现，初始化时生成高斯窗口）
    支持：批量图像对、单/多通道、GPU加速
    """
    def __init__(
        self,
        win_size: int = 11,
        win_sigma: float = 1.5,
        channel: int = 1,
        C1: float = 0.01**2,
        C2: float = 0.03**2,
        device: torch.device = None
    ):
        super().__init__()
        # 核心参数初始化
        self.win_size = win_size
        self.win_sigma = win_sigma
        self.channel = channel
        self.C1 = C1
        self.C2 = C2
        self.device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        
        # 初始化阶段生成高斯窗口（仅生成一次，复用）
        self.window = self._create_gaussian_window()

    def _create_gaussian_window(self) -> torch.Tensor:
        """生成高斯窗口（适配多通道，shape [C, 1, win_size, win_size]）"""
        # 1. 生成1D高斯核
        coords = torch.arange(self.win_size, device=self.device, dtype=torch.float32)
        coords -= (self.win_size - 1) / 2.0  # 中心对齐
        gauss = torch.exp(-(coords ** 2) / (2 * self.win_sigma ** 2))
        gauss = gauss / gauss.sum()  # 归一化

        # 2. 扩展为2D高斯核
        gauss_2d = gauss.unsqueeze(1) * gauss.unsqueeze(0)  # [win_size, win_size]
        
        # 3. 适配多通道（重复channel次）
        window = gauss_2d.unsqueeze(0).unsqueeze(0)  # [1, 1, win_size, win_size]
        window = window.repeat(self.channel, 1, 1, 1)  # [C, 1, win_size, win_size]
        
        # 4. 设为不训练的参数（避免梯度更新）
        self.register_buffer("gaussian_window", window)
        return window

    def forward(self, x: torch.Tensor, y: torch.Tensor, metric = "mssim") -> torch.Tensor:
        """
        前向计算批量图像对的SIM
        :param x: 批量图像1，shape [B, C, H, W]（C需和初始化的channel一致）
        :param y: 批量图像2，shape [B, C, H, W]
        :return: 每个图像对的SSIM值，shape [B]
        """
        """
        纯PyTorch特征相似度计算
        支持:cosine（余弦相似度）、euclidean（欧式距离）、manhattan（曼哈顿距离）
        """
        # 1. 设备对齐（确保输入和窗口在同一设备）
        x = x.to(self.device)
        y = y.to(self.device)

        # 不同度量方式
        if metric == "ssim":
            sim = self.SSIM(x, y)

        elif metric == "cosine":
            # 余弦相似度
            a_norm = F.normalize(x, p=2, dim=1)
            b_norm = F.normalize(y, p=2, dim=1)
            sim = torch.mm(a_norm, b_norm.t())
            # 转换为相似度（0~1）
            sim = (sim + 1) / 2
            
        elif metric == "euclidean":
            # 欧式距离 → 相似度
            dist = torch.cdist(x, y, p=2)
            # 归一化到0~1
            max_dist = torch.max(dist) + 1e-8
            sim = 1 - (dist / max_dist)
            
        elif metric == "manhattan":
            # 曼哈顿距离 → 相似度
            dist = torch.cdist(x, y, p=1)
            max_dist = torch.max(dist) + 1e-8
            sim = 1 - (dist / max_dist)
            
        else:
            raise ValueError(f"Unsupported metric: {metric}")
        
        return torch.clamp(sim, 0.0, 1.0)

    def SSIM(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        前向计算批量图像对的SSIM
        :param x: 批量图像1，shape [B, C, H, W]（C需和初始化的channel一致）
        :param y: 批量图像2，shape [B, C, H, W]
        :return: 每个图像对的SSIM值，shape [B]
        """
        
        # 2. 校验通道数
        if x.shape[1] != self.channel or y.shape[1] != self.channel:
            raise ValueError(f"输入通道数需为{self.channel}，当前x={x.shape[1]}, y={y.shape[1]}")
        
        # 3. 批量计算均值（卷积实现，groups=channel实现多通道独立计算）
        mu_x = F.conv2d(
            x, self.window, padding=self.win_size//2, groups=self.channel
        )
        mu_y = F.conv2d(
            y, self.window, padding=self.win_size//2, groups=self.channel
        )

        # 4. 批量计算方差和协方差
        mu_x2 = mu_x ** 2
        mu_y2 = mu_y ** 2
        mu_xy = mu_x * mu_y

        sigma_x2 = F.conv2d(x*x, self.window, padding=self.win_size//2, groups=self.channel) - mu_x2
        sigma_y2 = F.conv2d(y*y, self.window, padding=self.win_size//2, groups=self.channel) - mu_y2
        sigma_xy = F.conv2d(x*y, self.window, padding=self.win_size//2, groups=self.channel) - mu_xy

        # 5. 计算SSIM映射（shape [B, C, H, W]）
        ssim_numerator = (2 * mu_xy + self.C1) * (2 * sigma_xy + self.C2)
        ssim_denominator = (mu_x2 + mu_y2 + self.C1) * (sigma_x2 + sigma_y2 + self.C2)
        ssim_map = ssim_numerator / ssim_denominator

        # 6. 对每个图像的SSIM map取均值（通道+高+宽维度）
        batch_ssim = ssim_map.mean(dim=[1, 2, 3])
        return batch_ssim
    
def IOU(a, b, iou_type="iou", mode="xyxy"):
    """
    纯PyTorch IOU/GIOU/DIOU/CIOU计算
    """
    # 转为张量并标准化
    a = torch.as_tensor(a, dtype=torch.float32, device=DEVICE).reshape(-1, 4)
    b = torch.as_tensor(b, dtype=torch.float32, device=DEVICE).reshape(-1, 4)
    
    # 转换为xyxy格式
    a = ConvertCoords(a, mode=f"{mode}2xyxy")
    b = ConvertCoords(b, mode=f"{mode}2xyxy")

    # 计算宽高和面积
    a_w, a_h = a[:, 2] - a[:, 0], a[:, 3] - a[:, 1]
    b_w, b_h = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]  

    a_area = a_w * a_h
    b_area = b_w * b_h

    # 计算交集
    i_w = torch.minimum(a[:, 2].unsqueeze(1), b[:, 2]) - torch.maximum(a[:, 0].unsqueeze(1), b[:, 0])
    i_h = torch.minimum(a[:, 3].unsqueeze(1), b[:, 3]) - torch.maximum(a[:, 1].unsqueeze(1), b[:, 1])
    i_w = torch.clamp(i_w, min=0)
    i_h = torch.clamp(i_h, min=0)
    i_area = i_w * i_h
    
    # 计算并集
    u_area = a_area.unsqueeze(1) + b_area - i_area
    u_area = torch.clamp(u_area, min=1e-8) 

    # 基础IOU
    IoUs = i_area / u_area

    # 扩展IOU计算
    if iou_type in ["diou", "ciou"]:
        # 最小包围框
        c_w = torch.maximum(a[:, 2].unsqueeze(1), b[:, 2]) - torch.minimum(a[:, 0].unsqueeze(1), b[:, 0])
        c_h = torch.maximum(a[:, 3].unsqueeze(1), b[:, 3]) - torch.minimum(a[:, 1].unsqueeze(1), b[:, 1])
        c2 = c_w**2 + c_h**2 + 1e-8
        
        # 中心点距离平方
        a_center = (a[:, 0] + a[:, 2]).unsqueeze(1) / 2, (a[:, 1] + a[:, 3]).unsqueeze(1) / 2
        b_center = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
        rho2 = ((b_center[0] - a_center[0])**2 + (b_center[1] - a_center[1])**2)
        
        if iou_type == "ciou":
            # 长宽比一致性
            v = (4 / math.pi**2) * torch.pow(
                torch.atan(b_w / (b_h + 1e-8)) - torch.atan(a_w.unsqueeze(1) / (a_h.unsqueeze(1) + 1e-8)), 
                2
            )
            alpha = v / (v - IoUs + 1 + 1e-8)
            IoUs = IoUs - (rho2 / c2) - alpha * v
        else:  # DIOU
            IoUs = IoUs - rho2 / c2
            
    elif iou_type == "giou":
        # GIOU计算
        cw = torch.maximum(a[:, 2], b[:, 2]) - torch.minimum(a[:, 0], b[:, 0])
        ch = torch.maximum(a[:, 3], b[:, 3]) - torch.minimum(a[:, 1], b[:, 1])
        c_area = cw * ch + 1e-8
        IoUs = IoUs - (c_area - u_area) / c_area       

    return IoUs

def OKS(dks, gks, gt_bboxes, sigmas):
    """
    纯PyTorch OKS（Object Keypoint Similarity）计算
    """
    # 转为张量
    dks = torch.as_tensor(dks, dtype=torch.float32, device=DEVICE)  # [n, m]
    gks = torch.as_tensor(gks, dtype=torch.float32, device=DEVICE)  # [k, m]
    gt_bboxes = torch.as_tensor(gt_bboxes, dtype=torch.float32, device=DEVICE)  # [k, 4]
    sigmas = torch.as_tensor(sigmas, dtype=torch.float32, device=DEVICE)  # [num_kpts]
    
    n = dks.shape[0] if dks.dim() > 0 else 0
    k = gks.shape[0] if gks.dim() > 0 else 0
    num_kpts = len(sigmas)
    
    if n == 0 or k == 0:
        return torch.empty((n, k), device=DEVICE)
    
    # 初始化OKS矩阵
    oks = torch.zeros((n, k), device=DEVICE)
    
    # 提取x/y坐标
    xd = dks[:, 0::2].unsqueeze(1)  # [n, 1, num_kpts]
    yd = dks[:, 1::2].unsqueeze(1)
    xg = gks[:, 0::2].unsqueeze(0)  # [1, k, num_kpts]
    yg = gks[:, 1::2].unsqueeze(0)
    
    # 计算关键点距离
    dx = xd - xg
    dy = yd - yg
    dist_sq = dx**2 + dy**2  # [n, k, num_kpts]
    
    # 计算真实bbox面积
    gt_w = gt_bboxes[:, 2] - gt_bboxes[:, 0]
    gt_h = gt_bboxes[:, 3] - gt_bboxes[:, 1]
    gt_area = torch.abs(gt_w * gt_h).unsqueeze(0).unsqueeze(-1)  # [1, k, 1]
    
    # 计算方差
    vars = (sigmas * 2) ** 2  # [num_kpts]
    
    # 向量化计算OKS（替代双重循环）
    e = dist_sq / (vars * (gt_area + 1e-8) * 2)  # [n, k, num_kpts]
    oks = torch.sum(torch.exp(-e), dim=-1) / num_kpts  # [n, k]
    
    # 过滤极小值
    oks = torch.where(oks > 0.0001, oks, torch.tensor(0.0, device=DEVICE))
    
    return oks

def ConvertCoords(bboxes, mode="xyxy2tlwh"):
    """
    纯PyTorch bbox格式转换
    """
    assert mode in [
        "xyxy2tlwh", "tlwh2xyxy", "xyxy2xywh", "xywh2xyxy",
        "tlwh2xywh", "xywh2tlwh", "xyxy2xyxy"
    ], f"Unsupported mode: {mode}"

    if not torch.is_tensor(bboxes):
        bboxes = torch.as_tensor(bboxes, dtype=torch.float32, device=DEVICE)
    
    if bboxes.numel() == 0:
        return bboxes
    
    bboxes = bboxes.reshape(-1, 4)
    
    if mode == "xyxy2tlwh":
        tl = bboxes[..., :2]
        wh = bboxes[..., 2:] - bboxes[..., :2]
        bboxes = torch.cat([tl, wh], dim=-1)
    elif mode == "tlwh2xyxy":
        tl = bboxes[..., :2]
        br = tl + bboxes[..., 2:]
        bboxes = torch.cat([tl, br], dim=-1)
    elif mode == "xyxy2xywh":
        center = (bboxes[..., :2] + bboxes[..., 2:]) / 2
        wh = bboxes[..., 2:] - bboxes[..., :2]
        bboxes = torch.cat([center, wh], dim=-1)
    elif mode == "xywh2xyxy":
        center = bboxes[..., :2]
        wh = bboxes[..., 2:]
        tl = center - wh / 2
        br = center + wh / 2
        bboxes = torch.cat([tl, br], dim=-1)
    elif mode == "tlwh2xywh":
        tl = bboxes[..., :2]
        wh = bboxes[..., 2:]
        center = tl + wh / 2
        bboxes = torch.cat([center, wh], dim=-1)
    elif mode == "xywh2tlwh":
        center = bboxes[..., :2]
        wh = bboxes[..., 2:]
        tl = center - wh / 2
        bboxes = torch.cat([tl, wh], dim=-1)
    
    return bboxes

def linear_sum_assignment(cost_matrix: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """PyTorch匈牙利算法：
    等价于scipy.optimize.linear_sum_assignment
    :param cost_matrix: [N, M] torch.Tensor 成本矩阵（需为2D张量）
    :return: (row_ind, col_ind) 最优分配的行列索引
    """
    cost_matrix = cost_matrix.to(DEVICE, torch.float32)
    n, m = cost_matrix.shape
    
    # 标准化成本矩阵（确保方阵）
    if n > m:
        pad = torch.zeros((n, n - m), device=DEVICE)
        cost_matrix = torch.cat([cost_matrix, pad], dim=1)
    elif m > n:
        pad = torch.zeros((m - n, m), device=DEVICE)
        cost_matrix = torch.cat([cost_matrix, pad], dim=0)
    dim = max(n, m)
    
    # 初始化标签和匹配
    u = torch.zeros(dim + 1, device=DEVICE)
    v = torch.zeros(dim + 1, device=DEVICE)
    p = torch.zeros(dim + 1, dtype=torch.int64, device=DEVICE)
    way = torch.zeros(dim + 1, dtype=torch.int64, device=DEVICE)
    
    # 匈牙利算法核心
    for i in range(1, dim + 1):
        p[0] = i
        minv = torch.full((dim + 1,), float('inf'), device=DEVICE)
        used = torch.zeros(dim + 1, dtype=torch.bool, device=DEVICE)
        j0 = 0
        
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float('inf')
            j1 = 0
            cur = cost_matrix[i0 - 1] if i0 - 1 < n else torch.zeros(dim, device=DEVICE)
            
            for j in range(1, dim + 1):
                if not used[j]:
                    cur_v = cur[j - 1] - u[i0] - v[j] if j - 1 < m else -u[i0] - v[j]
                    if cur_v < minv[j]:
                        minv[j] = cur_v
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            
            for j in range(dim + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            
            j0 = j1
            if p[j0] == 0:
                break
        
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    
    # 提取有效匹配
    row_ind = []
    col_ind = []
    for j in range(1, dim + 1):
        if p[j] != 0 and p[j] - 1 < n and j - 1 < m:
            row_ind.append(p[j] - 1)
            col_ind.append(j - 1)
    
    return torch.tensor(row_ind, device=DEVICE), torch.tensor(col_ind, device=DEVICE)

def greedy_match(cost_matrix: torch.Tensor, threshold: float = float('inf')):
    """
    贪心匹配，返回匹配的行索引和列索引。
    当最小代价大于 threshold 时停止匹配。
    """
    N, M = cost_matrix.shape
    # 复制矩阵用于修改，标记已匹配的位置为无穷大
    cost = cost_matrix.clone()
    # 记录匹配结果
    row_ind = []
    col_ind = []

    # 向量化循环：每次找全局最小
    while True:
        # 找到当前最小的元素
        min_val = cost.min()
        if min_val == float('inf') or min_val > threshold:
            break
        # 找到其坐标
        min_flat = cost.argmin()
        r = min_flat // M
        c = min_flat % M

        # 记录匹配
        row_ind.append(r.item())
        col_ind.append(c.item())

        # 锁定该行和列（设为无穷大，不再参与匹配）
        cost[r, :] = float('inf')
        cost[:, c] = float('inf')

    # 转换为Tensor返回
    return torch.tensor(row_ind, device=cost_matrix.device), torch.tensor(col_ind, device=cost_matrix.device)


# 测试代码
if __name__ == "__main__":
    # 创建测试椎体实例
    vb1 = Vertebrae(
        label=3,
        keypoints=[[10,10], [20,10], [20,20], [10,20]],
        feature=torch.randn(1, 28, device=DEVICE),
        image=torch.randn(3, 100, 120, device=DEVICE)  # 模拟彩色图像
    )
    
    vb2 = Vertebrae(
        label=3,
        keypoints=[[12,12], [22,12], [22,22], [12,22]],
        feature=torch.randn(1, 28, device=DEVICE),
        image=torch.randn(3, 110, 90, device=DEVICE)
    )
    
    # 测试图像设置（验证合并后的set_image）
    vb1.set_image(torch.randn(200, 150, device=DEVICE), size=(128, 128))
    print(f"vb1.image shape: {vb1.image.shape}")  # 应输出 torch.Size([1, 128, 128])
    
    # 测试相似度计算
    print("\n=== 纯PyTorch相似度测试 ===")
    print(f"图像SSIM相似度: {vb1.compute_image_similarity(vb2):.4f}")
    print(f"特征余弦相似度: {vb1.compute_feature_similarity(vb2):.4f}")
    print(f"IOU: {vb1.IOU(vb2.bbox)[0,0]:.4f}")
    print(f"中心距离: {vb1.compute_distance(vb2):.4f}")
    
    # 测试OKS
    dks = [[10,10,20,20], [11,11,21,21]]
    gks = [[10,10,20,20]]
    gt_bboxes = [[5,5,25,25]]
    sigmas = [1.0, 1.0]
    oks = OKS(dks, gks, gt_bboxes, sigmas)
    print(f"\nOKS: {oks.cpu().numpy()}")
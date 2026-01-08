import torch
import numpy as np

def clamp_tensor_by_percentile(tensor, lower_percentile, upper_percentile):
    """
    完全向量化的百分比裁剪实现（最快）
    :param tensor: (C, H, W) 或 (B, C, H, W)
    :return: 裁剪后的张量
    """
    # 计算每个通道的分位数
    flat = tensor.flatten(start_dim=-2)  # (C, H*W) 或 (B, C, H*W)
    # print(f"Flat shape: {flat.shape}")
    lower = torch.quantile(flat, lower_percentile / 100, dim=-1, keepdim=True)
    upper = torch.quantile(flat, upper_percentile / 100, dim=-1, keepdim=True)
    
    # 保持维度用于广播
    if tensor.dim() == 3:  # (C, H, W)
        lower = lower.unsqueeze(-1)  # (C, 1, 1)
        upper = upper.unsqueeze(-1)
        # print(f"Lower shape: {lower.shape}, Upper shape: {upper.shape}")
    elif tensor.dim() == 4:  # (B, C, H, W)
        lower = lower.unsqueeze(-1)  # (B, C, 1, 1)
        upper = upper.unsqueeze(-1)
    
    return torch.clamp(tensor, min=lower, max=upper)

def correct_vignetting_radial_surface(image, sample_ratio=0.1):
    """
    支持 numpy 和 torch 张量的锅盖效应径向二次曲面矫正
    返回: corrected_image, fitted_surface, coefficients, r_squared
    # numpy
    corrected, surface, coef, r2 = correct_vignetting_radial_surface(image_np)
    # torch
    corrected, surface, coef, r2 = correct_vignetting_radial_surface(image_tensor)
    """
    # 判断类型
    is_torch = torch.is_tensor(image)
    if is_torch:
        height, width = image.shape[-2], image.shape[-1]
        device = image.device
        # 生成坐标
        y_coords = torch.arange(height, device=device).view(-1, 1).expand(height, width)
        x_coords = torch.arange(width, device=device).view(1, -1).expand(height, width)
        center_y = (height - 1) / 2
        center_x = (width - 1) / 2
        r = torch.sqrt((x_coords - center_x) ** 2 + (y_coords - center_y) ** 2)
        r_norm = r / r.max()
        flat_r = r_norm.flatten()
        flat_z = image.flatten()
        total_pixels = height * width
        if sample_ratio < 1.0:
            sample_size = int(total_pixels * sample_ratio)
            indices = torch.randperm(total_pixels, device=device)[:sample_size]
            flat_r = flat_r[indices]
            flat_z = flat_z[indices]
        features = torch.stack([torch.ones_like(flat_r), flat_r ** 2], dim=1)
        # 最小二乘拟合
        coef, _ = torch.lstsq(flat_z.unsqueeze(1), features)
        coefficients = coef[:2, 0]
        # 生成拟合曲面
        fitted_surface = coefficients[0] + coefficients[1] * r_norm ** 2
        # R²
        pred = features @ coefficients
        ss_res = torch.sum((flat_z - pred) ** 2)
        ss_tot = torch.sum((flat_z - flat_z.mean()) ** 2)
        r_squared = 1 - ss_res / ss_tot
        # 矫正
        original_mean = image.mean()
        corrected_image = image - fitted_surface + original_mean
        return corrected_image, fitted_surface, coefficients.cpu().numpy(), float(r_squared)
    else:
        height, width = image.shape
        y_coords, x_coords = np.meshgrid(np.arange(height), np.arange(width), indexing='ij')
        center_y = (height - 1) / 2
        center_x = (width - 1) / 2
        r = np.sqrt((x_coords - center_x) ** 2 + (y_coords - center_y) ** 2)
        r_norm = r / r.max()
        flat_r = r_norm.flatten()
        flat_z = image.flatten()
        total_pixels = height * width
        if sample_ratio < 1.0:
            sample_size = int(total_pixels * sample_ratio)
            indices = np.random.choice(total_pixels, sample_size, replace=False)
            flat_r = flat_r[indices]
            flat_z = flat_z[indices]
        features = np.column_stack([np.ones(len(flat_r)), flat_r ** 2])
        coefficients, residuals, rank, s = np.linalg.lstsq(features, flat_z, rcond=None)
        fitted_surface = coefficients[0] + coefficients[1] * r_norm ** 2
        r_squared = 1 - (residuals[0] / np.sum((flat_z - np.mean(flat_z)) ** 2)) if len(residuals) > 0 else None
        original_mean = np.mean(image)
        corrected_image = image - fitted_surface + original_mean
        return corrected_image, fitted_surface, coefficients, r_squared
    
if __name__ == "__main__":
    # 测试代码
    tensor = torch.randn(9, 224, 224)  # (C, H, W)

    lower_percentile = 10
    upper_percentile = 90
    
    clipped_tensor = clamp_tensor_by_percentile(tensor, lower_percentile, upper_percentile)
    
    print(f"Clipped Tensor ({lower_percentile}%-{upper_percentile}%):")
    print(clipped_tensor.shape)
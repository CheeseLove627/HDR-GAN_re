import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import math

def plot_1frame(input_tensor:torch.Tensor, frame_idx:int=1)->None:
    frame = input_tensor[frame_idx, :, :, :].cpu().numpy()  # 获取第 frame_idx 帧数据
    print("frame shape:", frame.shape)

    # 绘制每个通道
    fig, axes = plt.subplots(3, 3, figsize=(9, 9))  # 创建 2 行 4 列的子图
    fig.suptitle("Output Channels", fontsize=16)  # 设置总标题
    for i in range(9):
        ax = axes[i // 3, i % 3]  # 确定子图位置
        print(frame[i].max(), frame[i].min())  # 打印每个通道的最大值和最小值
        ax.imshow(frame[i], cmap='gray')  # 绘制灰度图

        ax.set_title(f"Channel {i + 1}")  # 设置子图标题
        ax.axis('off')  # 隐藏坐标轴
    plt.tight_layout(rect=[0, 0, 1, 0.95])  # 调整布局
    plt.show()
    plt.savefig('show1frame.png')

def plot_curves(input_tensor:torch.Tensor, output_tensor:torch.Tensor, min_trained, max_trained, ylim=[0,80], xlim=[6800,7800])->None:
    """
    绘制所有通道的输入输出曲线，并以 3x3 网格排列。
    参数:
        input_tensor: 输入张量，形状为 [B, C, H, W]
        output_tensor: 输出张量，形状为 [B, C, H, W]
    """
    color_out= "#1f77b4"   # blue
    color_within = "#d62728"  # red
    column_idx = 100 # 随机选择一列进行绘制

    num_channels = input_tensor.shape[1]  # 获取通道数
    assert num_channels == 9, "当前函数仅支持 9 个通道的绘制"

    fig = plt.figure(figsize=(8, 6))
    # two measurement point sets (each list has 9 entries, one per channel)
    idx_map1 = [7174.36,
                7181.58,
                7196.27,
                7147.54,
                7149.47,
                7186.13,
                7105.54,
                7082.61,
                7086.90]
    bb_T1 = 50.23

    idx_map2 = [7084.91,
                7094.76,
                7114.44,
                7067.62,
                7080.23,
                7107.32,
                7074.07,
                7057.44,
                7068.32]
    bb_T2 = 40.13

    k_map = [   8.95,
                8.69,
                8.19,
                8.00,
                6.93,
                7.89,
                4.93,
                2.93,
                2.31]
    for channel_idx in range(num_channels):
        input_column = input_tensor[0, channel_idx, :, column_idx].cpu().numpy()  # 提取指定列的输入数据
        output_column = output_tensor[0, channel_idx, :, column_idx].cpu().numpy()  # 提取指定列的输出数据

        # 在 3x3 网格的子图中绘制
        ax = plt.subplot(3, 3, channel_idx + 1)
        ax.grid(True)

        try:
            min_val = float(min_trained[channel_idx].item())
            max_val = float(max_trained[channel_idx].item())
        except Exception:
            # fallback if stored as numpy or list
            min_val = float(min_trained[channel_idx])
            max_val = float(max_trained[channel_idx])

        x = input_column
        y = output_column

        below_mask = (x < min_val) 
        within_mask = (x >= min_val) & (x <= max_val)
        above_mask = x > max_val

        # Shade the trained input range (only across the plotted y-range) and draw vertical boundary lines
        try:
            # compute y-range from data to limit the shading vertically
            y_vals = y if 'y' in locals() else output_column
            if hasattr(y_vals, 'size'):
                y_min = float(np.nanmin(y_vals))
                y_max = float(np.nanmax(y_vals))
            else:
                y_min, y_max = ax.get_ylim()

            # draw a thin shaded band between min_val and max_val (behind curves)
            ax.axvspan(min_val, max_val, color=color_within, alpha=0.12, zorder=0)

            # draw vertical dashed boundaries
            ax.axvline(min_val, color=color_within, linestyle='--', linewidth=0.9, zorder=1)
            ax.axvline(max_val, color=color_within, linestyle='--', linewidth=0.9, zorder=1)
        except Exception:
            # if values are weird, skip shading/lines
            pass
        
        # Plot each masked part separately (keeps continuity where applicable).
        # Plot AFTER the shading so lines are visible on top (higher zorder).
        if below_mask.any():
            ax.plot(x[below_mask], y[below_mask], color=color_out, linewidth=2, zorder=3)
        if within_mask.any():
            ax.plot(x[within_mask], y[within_mask], color=color_within, linewidth=2, zorder=3)
        if above_mask.any():
            ax.plot(x[above_mask], y[above_mask], color=color_out, linewidth=2, zorder=3)
        
        # Ensure the x-range for the fitted line uses the same DN domain as the plotted data
        try:
            bbx = np.linspace(np.min(x), np.max(x), 224)
        except Exception:
            bbx = np.linspace(6700, 7300, 224)
        # plot measured calibration points and a connecting line between them
        # compute fitted line (optional) for reference using k_map and first measurement set
        try:
            bby = (1.0 / k_map[channel_idx]) * bbx + (bb_T1 - (1.0 / k_map[channel_idx]) * idx_map1[channel_idx])
            ax.plot(bbx, bby, color='lightgray', linewidth=1, alpha=0.6, zorder=1)
        except Exception:
            pass

        # measurement points (two temperature readings)
        p1_x = idx_map1[channel_idx]
        p1_y = bb_T1
        p2_x = idx_map2[channel_idx]
        p2_y = bb_T2

        # draw connecting line between the two measurement points
        ax.plot([p1_x, p2_x], [p1_y, p2_y], color='gray', linewidth=2, alpha=0.9, zorder=2)

        # draw markers for both points (use different colors for clarity)
        ax.plot(p1_x, p1_y, 'o', linestyle='None', color=color_within, markersize=5, zorder=3)
        ax.plot(p2_x, p2_y, 'o', linestyle='None', color=color_within, markersize=5, zorder=3)
        # axis labels
        plt.xlabel(rf"DN of Ch{channel_idx}")
        plt.ylabel(rf"Uniform DN")

        # plt.title(rf"Channel {channel_idx}: $\mu m$", fontsize=14)  # 使用 LaTeX 渲染标题
        plt.xlabel(rf"DN of Ch{channel_idx}")  # 使用 LaTeX 渲染 x 轴标签
        plt.ylabel(rf"Temperature")  # 使用 LaTeX 渲染 y 轴标签

        plt.ylim(ylim[0], ylim[1])
        plt.xlim(xlim[0], xlim[1])
        ax.yaxis.set_major_locator(MultipleLocator(10))  # 设置 y 轴主刻度间隔为 10
        ax.xaxis.set_major_locator(MultipleLocator(300))  # 设置 x 轴主刻度间隔为 100


    # 添加全局图例（针对三种区间颜色）
    # Add legend: three line colors + shaded trained range
    legend_handles = [Line2D([0], [0], color=color_out, lw=2),
                      Line2D([0], [0], color=color_within, lw=2),
                      Patch(facecolor=color_within, alpha=0.18)]
    legend_labels = ["Untrained", "Trained", "Trained range (shaded)"]
    fig.legend(legend_handles, legend_labels, loc="upper right", fontsize=10, ncol=1, frameon=False)

    # plt.tight_layout()  # 调整子图间距
    # 自动调整子图间距，并留出顶部空间
    # plt.tight_layout(pad=2, rect=[0.05, 0.05, 0.95, 0.95])  # 将顶部区域留出 5% 的空间
    # plt.tight_layout(pad=2, rect=[0.05, 0.05, 0.95, 0.95])  # 将顶部区域留出 5% 的空间
    plt.tight_layout(pad=2, rect=[0.03, 0.03, 0.97, 0.9])  # 将顶部区域留出 10% 的空间

    
    plt.show()
    plt.savefig("channel_curves.png", dpi=300)

def plot_tensor_row_or_column(
    tensor1: torch.Tensor, 
    tensor2: torch.Tensor = None, 
    row: int = None, 
    column: int = None
) -> None:
    """
    从 BCHW 张量中提取某一行或某一列的数据并绘制图像。
    支持双纵坐标绘制两组数据，且所有子图共用相同的 y 轴范围。

    参数:
        tensor1 (torch.Tensor): 第一组输入张量，形状为 [B, C, H, W]。
        tensor2 (torch.Tensor, 可选): 第二组输入张量，形状为 [B, C, H, W]。
        row (int, 可选): 要提取的行索引。如果指定，则绘制该行。
        column (int, 可选): 要提取的列索引。如果指定，则绘制该列。
    """
    if row is None and column is None:
        raise ValueError("必须指定 row 或 column 参数之一。")

    # 确保输入张量是 4D
    if tensor1.ndim != 4 or (tensor2 is not None and tensor2.ndim != 4):
        raise ValueError("输入张量必须是 BCHW 形状的 4D 张量。")

    batch_size1, num_channels1, height1, width1 = tensor1.shape

    # 提取行或列数据
    if row is not None:
        if row >= height1:
            raise ValueError(f"指定的行索引 {row} 超出范围，高度为 {height1}。")
        data1 = tensor1[:, :, row, :]
        if tensor2 is not None:
            data2 = tensor2[:, :, row, :]
    else:
        if column >= width1:
            raise ValueError(f"指定的列索引 {column} 超出范围，宽度为 {width1}。")
        data1 = tensor1[:, :, :, column]
        if tensor2 is not None:
            data2 = tensor2[:, :, :, column]

    # -----------------------
    # Figure 1: 图像 + 红线标记
    # -----------------------
    n_rows_img, n_cols_img = 3, 3
    fig_img, axes_img = plt.subplots(n_rows_img, n_cols_img, figsize=(4 * n_cols_img, 3 * n_rows_img))
    axes_img_flat = axes_img.flatten()

    display_channels_img = min(9, num_channels1)
    for i in range(display_channels_img):
        ax = axes_img_flat[i]
        ch_img = tensor1[0, i].cpu().numpy()
        im = ax.imshow(ch_img, cmap='gray', origin='upper')
        ax.set_title(f'Channel {i+1}')
        if row is not None:
            ax.axhline(row, color='red', linewidth=1.5)
        else:
            ax.axvline(column, color='red', linewidth=1.5)
        ax.axis('off')
        plt.colorbar(im, ax=ax, shrink=0.7)
    for j in range(display_channels_img, n_rows_img * n_cols_img):
        axes_img_flat[j].axis('off')
    plt.tight_layout()

    # -----------------------
    # Figure 2: 每个通道的曲线 + 统一的 y 轴范围
    # -----------------------
    n_rows, n_cols = 3, 3
    fig_curves, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 3 * n_rows))
    axes_flat = axes.flatten()

    display_channels = min(9, num_channels1)

    # 先计算全局 y 轴范围
    all_values = []
    for i in range(display_channels):
        all_values.append(data1[0, i, :].cpu())
        if tensor2 is not None:
            all_values.append(data2[0, i, :].cpu())
    all_values = torch.cat(all_values)
    global_min, global_max = all_values.min().item(), all_values.max().item()

    # 在每个子图中绘制曲线并设置相同的 ylim
    for i in range(display_channels):
        ax = axes_flat[i]
        y1 = data1[0, i, :].cpu().numpy()
        ax.plot(y1, label='Tensor1', color='blue')
        ax.set_title(f'Channel {i + 1}')
        ax.set_xlabel('Index')
        ax.set_ylabel('Tensor1', color='blue')
        ax.tick_params(axis='y', labelcolor='blue')
        ax.grid(True)
        ax.set_ylim(global_min, global_max)  # ✅ 设置统一的 y 轴范围

        if tensor2 is not None:
            y2 = data2[0, i, :].cpu().numpy()
            ax2 = ax.twinx()
            ax2.plot(y2, label='Tensor2', color='green')
            ax2.set_ylabel('Tensor2', color='green')
            ax2.tick_params(axis='y', labelcolor='green')
            ax2.set_ylim(global_min, global_max)  # ✅ 双轴也保持一致

    # 隐藏多余的子图
    for j in range(display_channels, n_rows * n_cols):
        axes_flat[j].axis('off')

    plt.tight_layout()
    plt.savefig('tensor_row_or_column_plot.png')
    plt.show()
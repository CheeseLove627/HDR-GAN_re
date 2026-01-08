import numpy as np
import torch
from collections import deque
import os
import re
from datetime import datetime

class BaseDataLoader(object):
    """
    Nonuse torch.utils.data
    """
    def __init__(self, filename, batch_size, shuffle, logger):
        """
        Initialization data file path, batch data size, shuffle data
        Read data from data file
        Preprocess the data
        Spilt the data according to batch_size
        """
        # 保存基本参数，具体数据在子类读取后存入 self.data_tensor
        self.filename = filename
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.logger = logger

        # 数据张量（按帧为第一维），以及可选的打乱索引
        self.data_tensor = None
        self.label_tensor = None
        self._perm = None
    def __len__(self):
        """
        How many batch
        """
        # 基于 data_tensor 的第一维长度和 batch_size 计算批次数
        if self.data_tensor is None:
            return 0
        total = int(self.data_tensor.size(0))
        return (total + int(self.batch_size) - 1) // int(self.batch_size)
    def __getitem__(self, index):
        """
        Return batch_size data pairs
        """
        if self.data_tensor is None:
            raise IndexError("Data not loaded yet")
        num_batches = len(self)
        if index < 0 or index >= num_batches:
            raise IndexError(f"Index {index} out of range (num_batches={num_batches})")
        start = index * self.batch_size
        end = min(start + self.batch_size, int(self.data_tensor.size(0)))
        data_batch = self.data_tensor[start:end]
        # 如果存在 label_tensor，也按相同的索引切片并返回
        if self.label_tensor is not None:
            label_batch = self.label_tensor[start:end]
        else:
            label_batch = None
        return data_batch, label_batch
    def __read_data(self,):
        pass
    def __preprocess_data(self,):
        pass

class IRDataLoader(BaseDataLoader):
    def __init__(self, data_path_list, batch_size, shuffle, preprocess, logger, width=1280, height=1024, dtype=np.uint16, if_flip=False):
        super().__init__(data_path_list, batch_size, shuffle, logger)
        # Additional initialization if needed
        self.data_path_list = data_path_list
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.preprocess = preprocess
        self.width = width
        self.height = height
        self.dtype = dtype
        self.logger = logger
        self.if_flip = if_flip

        self.frame_size = width * height * np.dtype(dtype).itemsize
        self.raw_file_list = self.get_raw_files(self.data_path_list)
        self.raw_file_list = sorted(self.raw_file_list, key=self.extract_timestamp_from_name)
        offset_0715 = [(10, -33), (24, -36), (42, -36), (12, -9), (28, -9), (44, -11), (16, 16), (33, 13), (45, 11)]
        self.regions = self.generate_regions(self.width, self.height, 330, 280, offset_0715)
        self.regions = self.crop_center_region(self.regions, ratio=0.5)
        self.logger.debug(f"Loading regions: {self.regions}")
        self.base_mean = None
        # 温漂均值区域
        self.region_h = slice(600,900)
        self.region_w = slice(850,900)

        self.data_tensor, self.base_mean_tensor = self.__read_data()
        # 默认先无标签；如果设置了 augment，会在下面的 augment_with_noise 中生成 label_tensor
        self.label_tensor = None  # Placeholder for labels if needed

    def __len__(self):
        # Delegate to BaseDataLoader which computes number of batches based on batch_size
        return super().__len__()

    def __getitem__(self, index):
        # Delegate to BaseDataLoader which slices data_tensor (and label_tensor) by batch_size
        # 返回 (data_batch, label_batch) 其中 label_batch 可能为 None
        return super().__getitem__(index)

    def __read_data(self):
        self.logger.debug("-----------read data-----------")
        tensor_list = []
        base_list = []
        for raw_file in self.raw_file_list:
            self.logger.debug(f"Reading file: {raw_file}")
            # Implement the logic to read data from the file
            data_1file, mean_1file = self.load_data(raw_file)

            base_list.append(mean_1file)
            if self.preprocess:
                data_1file = self.__preprocess_data(data_1file)
            tensor_list.append(data_1file)
            
        self.logger.debug("------read data finished-------")
        if len(tensor_list) == 0:
            return torch.empty((0,))
        data_all = torch.cat(tensor_list, dim=0)
        base_mean_all = torch.cat(base_list, dim=0)
        # 如果需要 shuffle，在这里一次性打乱帧的顺序（按帧为第一维）
        if getattr(self, 'shuffle', False):
            try:
                perm = torch.randperm(data_all.size(0))
                data_all = data_all[perm]
                base_mean_all = base_mean_all[perm]
                self._perm = perm
            except Exception:
                # 如果发生意外，保持原始顺序
                self.logger.debug("shuffle failed, keep original order")
        # 将完整张量返回，基类或 __getitem__ 会按 batch 切片
        return data_all, base_mean_all

    def get_raw_files(self, data_path_list):
        raw_file_list = []
        for data_path in data_path_list:
            if os.path.isfile(data_path):
                raw_file_list.append(data_path)
            elif os.path.isdir(data_path):
                for file in os.listdir(data_path):
                    if file.endswith('.raw'):
                        raw_file_list.append(os.path.join(data_path, file))
        return raw_file_list

    def crop_center_region(self,regions, ratio=0.5):
        """
        将每个区域裁剪为中心部分，比例可设置。
        输入:
            regions: [(x1, x2, y1, y2), ...]
            ratio: float, 保留比例（0 < ratio <= 1）
                - 0.5 表示中心的 1/2
                - 0.33 表示中心的 1/3
                - 1.0 表示不裁剪
        输出:
            new_regions: [(x1, x2, y1, y2), ...]
        """
        assert 0 < ratio <= 1, "ratio 必须在 (0, 1] 之间"

        new_regions = []
        for (x1, x2, y1, y2) in regions:
            # 原始宽高
            w = x2 - x1
            h = y2 - y1

            # 中心点
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2

            # 新宽高 = 原宽高 * ratio
            new_w = w * ratio
            new_h = h * ratio

            # 新边界
            new_x1 = int(cx - new_w / 2)
            new_x2 = int(cx + new_w / 2)
            new_y1 = int(cy - new_h / 2)
            new_y2 = int(cy + new_h / 2)

            new_regions.append((new_x1, new_x2, new_y1, new_y2))
        return new_regions

    def extract_timestamp_from_name(self, filename):
        # 匹配形如 YYMMDD_HHMMSS 的时间戳
        pattern = r'(\d{6}_\d{6})'
        match = re.search(pattern, os.path.basename(filename))
        if match:
            timestamp_str = match.group(1)
            # 解析为 datetime 对象
            try:
                # 将年份补成四位数，比如 25 -> 2025
                dt = datetime.strptime(timestamp_str, '%y%m%d_%H%M%S')
                return dt
            except ValueError:
                # 若解析失败，打印警告并返回最小时间
                print(f"Warning: 无法解析时间戳 {timestamp_str} 来自 {filename}")
                return datetime.min
        else:
            # 未找到时间戳
            print(f"Warning: 文件名中未找到时间戳 {filename}")
            return datetime.min
        
    def load_data(self, data_path):
        data=[]
        base_mean = []
        num_frames = os.path.getsize(data_path) // self.frame_size
        # 打开数据文件
        with open(data_path, 'rb') as f:
            for i in range(num_frames):
                # Read a frame
                frame_data = f.read(self.frame_size)
                if len(frame_data) != self.frame_size:
                    break
                # Convert data to numpy array
                if self.if_flip:
                    img16 = np.fliplr(np.flipud(np.frombuffer(frame_data, dtype=self.dtype).reshape((self.height, self.width))))
                else:
                    img16 = np.frombuffer(frame_data, dtype=self.dtype).reshape((self.height, self.width))
                base_mean.append(img16[self.region_h, self.region_w].mean())
                img_list0 = []
                img_list1 = []
                img_list2 = []
                for idx, (start_h, end_h, start_w, end_w) in enumerate(self.regions):
                    if idx%3 == 0:
                        img_list0.append(img16[start_h:end_h, start_w:end_w])
                    elif idx%3 == 1:
                        img_list1.append(img16[start_h:end_h, start_w:end_w])
                    elif idx%3 == 2:
                        img_list2.append(img16[start_h:end_h, start_w:end_w])
                data.append(np.array((img_list0 + img_list1 + img_list2)))
        return torch.tensor(np.array(data), dtype=torch.float32), torch.tensor(np.array(base_mean), dtype=torch.float32)

    # generate_regions函数用于生成9个区域的坐标list
    @staticmethod
    def generate_regions(max_width, max_height, sub_width, sub_height, offsets=None):
        if offsets is None:
            offsets = [(0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0)]
        
        regions = []
        left_y = (max_height - 3*sub_height)//4
        left_x = (max_width - 3*sub_width)//4
        for i, (y_offset, x_offset) in enumerate(offsets):
            y = (i % 3) * sub_height + y_offset + left_y*(i % 3 + 1)
            x = (i // 3) * sub_width + x_offset + left_x*(i // 3 + 1)

            # 确保区域不超出边界
            x_start = max(0, x)
            if x + sub_width > max_width:
                x_end = max_width
                x_start = max_width - sub_width
            else:
                x_end = x + sub_width
            y_start = max(0, y)
            if y + sub_height > max_height:
                y_end = max_height
                y_start = max_height - sub_height
            else:
                y_end = y + sub_height

            regions.append((y_start, y_end, x_start, x_end))
        return regions
    
    @staticmethod
    def norm_255(input):
        if input.ndim == 2:
            return ((input - input.min()) / (input.max() - input.min()) * 255).astype(np.uint8)
        elif input.ndim == 3:
            # 对每个通道独立进行归一化
            normalized = np.zeros_like(input, dtype=np.uint8)
            for i in range(input.shape[0]):
                channel = input[i]
                normalized[i] = ((channel - channel.min()) / (channel.max() - channel.min()) * 255).astype(np.uint8)
            return normalized
        else:
            raise ValueError('Input tensor must be 2D or 3D')
    @staticmethod
    def magic_wand(img, start_point, tolerance):
        height, width = img.shape
        visited = np.zeros((height, width), dtype=bool)
        region = np.zeros((height, width), dtype=bool)
        queue = deque([start_point])
        start_value = img[start_point]
        
        while queue:
            x, y = queue.popleft()
            if visited[x, y]:
                continue
            visited[x, y] = True
            if abs(int(img[x, y]) - int(start_value)) <= tolerance:
                region[x, y] = True
                for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < height and 0 <= ny < width and not visited[nx, ny]:
                        queue.append((nx, ny))
        
        return region
    @staticmethod
    def tensor_region(tensor, region):
        region_tensor = torch.tensor(region, dtype=torch.bool)
        return tensor[..., region_tensor]
    @staticmethod
    def shift_corr(tensor, base_tensor, if_points=False):
        if if_points:
            base_mean_plane = torch.mean(base_tensor - base_tensor[0, ...], dim=-1, keepdim=True)
        else:
            base_mean_plane = torch.mean(base_tensor - base_tensor[0, ...], dim=(-2, -1), keepdim=True)
        corr_tensor = tensor - base_mean_plane
        return corr_tensor, base_mean_plane
    @staticmethod
    def remove_channel(tensor, dim, index):
        """
        从张量中移除指定维度的某个通道
        :param tensor: 输入张量 (torch.Tensor)
        :param dim: 指定的维度 (int)
        :param index: 要移除的通道序号 (int)
        :return: 移除指定通道后的新张量
        """
        if dim < 0:
            dim += tensor.dim()  # 支持负维度索引

        if index < 0 or index >= tensor.size(dim):
            raise ValueError(f"Index {index} is out of bounds for dimension {dim} with size {tensor.size(dim)}")

        # 使用 torch.cat 拼接移除指定通道后的张量
        return torch.cat((tensor.narrow(dim, 0, index), tensor.narrow(dim, index + 1, tensor.size(dim) - index - 1)), dim=dim)

    def get_1frame_1chan(self, frame_idx, ch_idx):
        return self.data[frame_idx][ch_idx]
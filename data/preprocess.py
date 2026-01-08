import numpy as np
import matplotlib.pyplot as plt
import cv2


__all__ = ['raw_ir_dataset']

class raw_ir_dataset:
    def __init__(self, data_path, width, height, dtype, offsets=None):
        self.data_path = data_path
        self.width = width
        self.height = height
        self.dtype = dtype
        self.frame_size = width * height * np.dtype(dtype).itemsize
        self.regions = [
            (44 - 2, 44 + 290 - 2, 20 + 7 + 4, 360 + 7 + 4), (49 - 2, 49 + 290 - 2, 450 + 4 + 4, 790 + 4 + 4),
            (55 - 2, 55 + 290 - 2, 870 + 9 + 4, 1210 + 9 + 4),
            (390 - 5 - 5, 390 - 5 + 290 - 5, 20 + 3 + 4, 360 + 3 + 4), (390 - 5, 390 + 290 - 5, 450 + 4, 790 + 4),
            (390 + 6 - 5, 390 + 290 + 6 - 5, 872 + 5 + 4, 1212 + 5 + 4),
            (725 + 3 - 5, 1024 - 6 - 5, 20 + 4, 360 + 4), (725 + 9 - 6, 1024 - 6, 450, 790),
            (725 + 9, 1024, 872 + 5, 1212 + 5)
        ]
        self.data16 = []
        self.data8 = []
        self.full_data16 = []
        self.frame_len = 0
        if offsets:
            self.offsets = offsets
            self.regions = raw_ir_dataset.generate_regions(self.width, self.height, 340, 290, offsets)
        else:
            self.offsets = [(0, -33), (9, -38), (28, -40), (7, -10), (18, -14), (31, -20), (12, 9), (23, 6), (37, 1)]
        self.load_data()

    def norm_255(self, region, idx=-1):
        region_min, region_max = region.min(), region.max()
        # if idx == -1:
        #     print(f"Region - Min: {region_min}, Max: {region_max}")
        # else:
        #     print(f"Region: {idx} Min: {region_min}, Max: {region_max}")
        return ((region - region_min) / (region_max - region_min) * 255).astype(np.uint8)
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

    def load_data(self, regions=None):
        self.frame_len = 0
        # 打开数据文件
        with open(self.data_path, 'rb') as f:
            while True:
                frame_data = f.read(self.frame_size)
                if len(frame_data) != self.frame_size:
                    print("Insufficient file data, unable to read complete frame")
                    break
                img16 = np.fliplr(np.flipud(np.frombuffer(frame_data, dtype=self.dtype).reshape((self.height, self.width))))
                if regions is None:
                    pass
                else:
                    split_img_8 = [None] * 9
                    split_img_16 = [None] * 9
                    # 处理每个区域
                    for idx, (start_h, end_h, start_w, end_w) in enumerate(self.regions):
                        region = img16[start_h:end_h, start_w:end_w]
                        split_img_8[idx] = self.norm_255(region)
                        split_img_16[idx] = region
                    self.data8.append(np.stack(split_img_8, axis=0))
                    self.data16.append(np.stack(split_img_16, axis=0))
                self.full_data16.append(np.stack(img16, axis=0))
                self.frame_len += 1

    def split_from_regions(self, regions):
        for i in range(self.frame_len):
            split_img_8 = [None] * 9
            split_img_16 = [None] * 9
            # 处理每个区域
            for idx, (start_h, end_h, start_w, end_w) in enumerate(regions):
                region = self.full_data16[i][start_h:end_h, start_w:end_w]
                split_img_8[idx] = self.norm_255(region)
                split_img_16[idx] = region
            self.data8.append(np.stack(split_img_8, axis=0))
            self.data16.append(np.stack(split_img_16, axis=0))

    def resplit_1frame_regions(self, frame_idx, regions):
        split_img_8 = [None] * 9
        split_img_16 = [None] * 9
        for idx, (start_h, end_h, start_w, end_w) in enumerate(regions):
            region = self.full_data16[frame_idx][start_h:end_h, start_w:end_w]
            split_img_8[idx] = self.norm_255(region)
            split_img_16[idx] = region
        self.data8[frame_idx] = np.stack(split_img_8, axis=0)
        self.data16[frame_idx] = np.stack(split_img_16, axis=0)

    def simple_split9(self):
        regions = raw_ir_dataset.generate_regions(self.width, self.height, 330, 280)
        self.split_from_regions(regions)


    def split_from_saved_regions(self):
        self.split_from_regions(self.regions)

    def display_img8_full_1frame(self, frame_idx):
        current_frame = self.data8[frame_idx]
        plt.imshow(current_frame, cmap='gray')
        plt.pause(0.0125)

    def display_img8_full(self):
        for i in range(self.frame_len):
            self.display_img8_full_1frame(i)

    def display_img8_9ch_1frame(self, frame_idx, diff_idx=-1):
        current_frame = self.data8[frame_idx]
        if diff_idx > 0:
            current_frame[0] = self.norm_255(self.data16[frame_idx][0] - self.data16[frame_idx][diff_idx])
        # 将数组重新排列为3x3的形状
        temp = current_frame.reshape(3, 3, current_frame.shape[1], current_frame.shape[2])
        # 初始化一个空的列表来存储拼接后的行
        rows = []
        # 遍历每一行
        for j in range(3):
            temp = [current_frame[j + k * 3] for k in range(3)]
            # 将每一行的3个3x3数组拼接起来
            row = np.concatenate(temp, axis=1)
            rows.append(row)

        # 将所有行拼接起来
        current_frame_cat = np.concatenate(rows, axis=0)
        # print(current_frame_cat.shape)
        plt.imshow(current_frame_cat, cmap='gray')
        plt.pause(0.0125)

    def display_img8_9ch(self):
        for i in range(self.frame_len):
            self.display_img8_9ch_1frame(i)


if __name__ == '__main__':
    ir = raw_ir_dataset('../raw_data/ir_out.dat', 1280, 1024, np.uint16)
    print(raw_ir_dataset.data16[10][1, 20, 20])
    plt.imshow(raw_ir_dataset.data8[10][1, :, :], cmap='gray')

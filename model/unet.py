import torch
import torch.nn as nn
import torch.nn.functional as F
from model.base_model import BaseModel
import torchvision.models as tvmodels
import logging

class ResNet(BaseModel):
    def __init__(self, block, num_blocks, num_classes=10):
        super(ResNet, self).__init__()
        self.in_planes = 64

        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)  # 添加 relu 属性
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)
        self.linear = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.avg_pool2d(out, 4)
        out = out.view(out.size(0), -1)
        out = self.linear(out)
        return out

class BasicBlock(BaseModel):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out
    
def ResNet18():
    return ResNet(BasicBlock, [2, 2, 2, 2])


class UNetResNet(BaseModel):
    def __init__(self, input_channels=9, output_channels=9, pretrained=True):
        super(UNetResNet, self).__init__()
        # 使用 ResNet18 作为编码器
        resnet = ResNet18()
        if pretrained:
            tv_resnet = tvmodels.resnet18(pretrained=True)
            tv_sd = tv_resnet.state_dict()
            my_sd = resnet.state_dict()

            # 只保留那些在 my_sd 中存在且形状匹配的键（跳过 conv1、fc/linear 等不匹配项）
            filtered = {k: v for k, v in tv_sd.items() if k in my_sd and my_sd[k].shape == v.shape}

            # 更新 my_sd 并加载
            my_sd.update(filtered)
            resnet.load_state_dict(my_sd)

        # 修改 ResNet18 的第一层卷积以支持 9 通道输入
        resnet.conv1 = nn.Conv2d(input_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        
        self.encoder1 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)  # 第一层
        self.encoder2 = resnet.layer1  # 第二层
        self.encoder3 = resnet.layer2  # 第三层
        self.encoder4 = resnet.layer3  # 第四层
        self.encoder5 = resnet.layer4  # 第五层

        # 解码器部分
        self.upconv4 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.decoder4 = self._decoder_block(512, 256)
        
        self.upconv3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.decoder3 = self._decoder_block(256, 128)
        
        self.upconv2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.decoder2 = self._decoder_block(128, 64)
        
        self.upconv1 = nn.ConvTranspose2d(64, 64, kernel_size=2, stride=2)
        self.decoder1 = self._decoder_block(64 + 64, 64)

        # 最终输出层（9通道输出）
        self.final_conv = nn.Conv2d(64, output_channels, kernel_size=1)

    def _decoder_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    @staticmethod
    def _center_crop(tensor: torch.Tensor, size: tuple) -> torch.Tensor:
        """Center-crop a 4D tensor (B,C,H,W) to target size (h,w)."""
        _, _, h, w = tensor.size()
        th, tw = size
        if h == th and w == tw:
            return tensor
        start_h = max((h - th) // 2, 0)
        start_w = max((w - tw) // 2, 0)
        end_h = start_h + th
        end_w = start_w + tw
        return tensor[..., start_h:end_h, start_w:end_w]

    def forward(self, x):
        # 编码器部分
        enc1 = self.encoder1(x)  # 输出大小: (64, H/2, W/2)
        enc2 = self.encoder2(enc1)  # 输出大小: (64, H/4, W/4)
        enc3 = self.encoder3(enc2)  # 输出大小: (128, H/8, W/8)
        enc4 = self.encoder4(enc3)  # 输出大小: (256, H/16, W/16)
        enc5 = self.encoder5(enc4)  # 输出大小: (512, H/32, W/32)

        # 解码器部分
        dec4 = self.upconv4(enc5)  # 上采样
        if dec4.shape[2:] != enc4.shape[2:]:
            mh = min(dec4.size(2), enc4.size(2))
            mw = min(dec4.size(3), enc4.size(3))
            dec4 = self._center_crop(dec4, (mh, mw))
            enc4 = self._center_crop(enc4, (mh, mw))
        dec4 = torch.cat((dec4, enc4), dim=1)  # 跳跃连接
        dec4 = self.decoder4(dec4)

        dec3 = self.upconv3(dec4)
        if dec3.shape[2:] != enc3.shape[2:]:
            mh = min(dec3.size(2), enc3.size(2))
            mw = min(dec3.size(3), enc3.size(3))
            dec3 = self._center_crop(dec3, (mh, mw))
            enc3 = self._center_crop(enc3, (mh, mw))
        dec3 = torch.cat((dec3, enc3), dim=1)
        dec3 = self.decoder3(dec3)

        dec2 = self.upconv2(dec3)
        if dec2.shape[2:] != enc2.shape[2:]:
            mh = min(dec2.size(2), enc2.size(2))
            mw = min(dec2.size(3), enc2.size(3))
            dec2 = self._center_crop(dec2, (mh, mw))
            enc2 = self._center_crop(enc2, (mh, mw))
        dec2 = torch.cat((dec2, enc2), dim=1)
        dec2 = self.decoder2(dec2)

        # 使用 interpolate 替代 upconv1
        dec1 = F.interpolate(dec2, size=enc1.shape[2:], mode='bilinear', align_corners=False)
        if dec1.shape[2:] != enc1.shape[2:]:
            mh = min(dec1.size(2), enc1.size(2))
            mw = min(dec1.size(3), enc1.size(3))
            dec1 = self._center_crop(dec1, (mh, mw))
            enc1 = self._center_crop(enc1, (mh, mw))
        dec1 = torch.cat((dec1, enc1), dim=1)
        dec1 = self.decoder1(dec1)

        # 最终输出
        out = self.final_conv(dec1)
        return out

import torch
import argparse
import numpy as np
import torch.nn as nn
from torch.nn import functional as F
import matplotlib.pyplot as plt
from torch.optim.lr_scheduler import ReduceLROnPlateau

from data.dataloader import IRDataLoader
from trainer.unet_trainer import UNetTrainer
from config import Config,Logger
from model.unet import UNetResNet
from utils.util import get_optimizer, initialize_weights
import os
import torch.nn as nn

parser = argparse.ArgumentParser()

# dataset parameter
parser.add_argument('--train_data', type=str, default='/data/xiong/train')
parser.add_argument('--valid_data', type=str, default='datasets/test.json')
parser.add_argument('--batch_size', type=int, default=32)
parser.add_argument('--shuffle', type=bool, default=False)
parser.add_argument('--preprocess', type=bool, default=True)
parser.add_argument('--width', type=int, default=1280)
parser.add_argument('--height', type=int, default=1024)

# # model parameter
# parser.add_argument('--h_dim', type=int, default=360)
# parser.add_argument('--emb_dim', type=int, default=300)
# parser.add_argument('--pos_dim', type=int, default=30)
# parser.add_argument('--n_mlp_layers', type=int, default=1)
# parser.add_argument('--n_blocks', type=int, default=2)
# parser.add_argument('--n_heads', type=int, default=3)
# parser.add_argument('--topn', type=int, default=1e10)
# parser.add_argument('--rnn', type=bool, default=True)
# parser.add_argument('--rnn_dim', type=int, default=300)
# parser.add_argument('--n_rnn_layers', type=int, default=1)
# parser.add_argument('--rnn_dropout', type=float, default=0.5, help='The rate at which randomly set a word to UNK.')
# parser.add_argument('--n_sub_layers_first', type=int, default=2)
# parser.add_argument('--n_sub_layers_second', type=int, default=4, help='Num of the second sublayers in dcgcn block.')
# parser.add_argument('--dropout', type=float, default=0.3, help='GCN layer dropout rate.')
# parser.add_argument('--emb_dropout', type=float, default=0.3)
# parser.add_argument('--self_loop', type=bool, default=True)
# parser.add_argument('--pooling', choices=['max', 'avg', 'sum', 'self-att', 'cnn'], default='max', help='Pooling function type. Default max.')

# Loss function and Optimizer parameter
parser.add_argument('--lr', type=float, default=5e-3)
parser.add_argument('--optimizer', choices=['sgd', 'adam', 'adamax'], default='sgd', help='Optimizer: sgd, adagrad, adam or adamax.')
# parser.add_argument('--conv_l2', type=float, default=0, help='L2-weight decay on conv layers only.')
# parser.add_argument('--pooling_l2', type=float, default=0.002, help='L2-penalty for all pooling output.')
parser.add_argument('--lr_decay', type=float, default=0.9, help='Learning rate decay rate.')
parser.add_argument('--lr_decay_patience', type=int, default=6)

# # train parameter
parser.add_argument('--epochs', type=int, default=200)
parser.add_argument('--save_dir', type=str, default='./saved_models')
parser.add_argument('--save_epochs', type=int, default=5, help='Save model checkpoints every k epochs.')
parser.add_argument('--early_stop', type=bool, default=True)
parser.add_argument('--patience', type=int, default=20)
parser.add_argument('--resume', type=bool, default=True)
parser.add_argument('--resume_path', type=str, default='./saved_models/model_best.pt')
parser.add_argument('--log_step', type=int, default=20)
parser.add_argument('--max_grad_norm', type=float, default=5.0, help='Gradient clipping.')

# other
parser.add_argument('--cuda', type=bool, default=torch.cuda.is_available())
parser.add_argument('--gpus', type=list, default=[1, 2, 3])
parser.add_argument('--config_file', type=str, default='./config.json')
parser.add_argument('--seed', type=int, default=1234)
parser.add_argument('--use_dataparallel', type=bool, default=True)


args = parser.parse_args()
logger = Logger()
cfg = Config(logger=logger, args=args)
cfg.print_config()
cfg.save_config(cfg.config['config_file'])


# dataloader
# filename, batch_Size, vocab,  logger, word_dropout=0.01, eval=False, lower=True
data_loader = IRDataLoader(cfg.config['train_data'], 
                           batch_size=cfg.config['batch_size'], 
                           shuffle=cfg.config['shuffle'],
                           preprocess=cfg.config['preprocess'],
                           logger=logger,
                           width=cfg.config['width'],
                           height=cfg.config['height'])

print("Data length:", len(data_loader))
sample_data = data_loader[0]
print("Sample data shape:", sample_data.shape)

max_vals = torch.amax(data_loader.data_tensor, dim=(2, 3))

# 绘制每个通道的曲线
plt.figure(figsize=(10, 5))
for c in range(max_vals.shape[1]):
    plt.plot(max_vals[:, c].cpu().numpy(), label=f'Channel {c+1}', alpha=0.8)

plt.xlabel('Sample Index')
plt.ylabel('Max Value per Channel')
plt.title('Per-Channel Max Value Curve across Samples')
plt.legend(ncol=3)
plt.grid(True)
plt.tight_layout()
plt.show()
plt.savefig('per_channel_max_values_preprocess.png')

# model
# Device and multi-GPU (DataParallel) setup
gpus = cfg.config.get('gpus', [])
use_dp = cfg.config.get('use_dataparallel', False)
device = torch.device('cuda' if cfg.config['cuda'] and torch.cuda.is_available() else 'cpu')

model = UNetResNet(input_channels=9, output_channels=9, pretrained=True)

if use_dp and len(gpus) > 1 and torch.cuda.is_available():
    # Wrap with DataParallel across the provided GPU ids
    # Note: device ids refer to CUDA device indices available to this process
    try:
        model = nn.DataParallel(model, device_ids=gpus)
        logger.info(f"Using DataParallel on GPUs: {gpus}")
    except Exception as e:
        logger.debug(f"Failed to enable DataParallel with device_ids={gpus}: {e}")

model = model.to(device)
logger.info(f"Model moved to device: {device}")
logger.info(model)

# optimizer and criterion
param = [p for p in model.parameters() if p.requires_grad]
optimizer = get_optimizer(cfg.config['optimizer'], param, lr=cfg.config['lr'])
# optimizer = torch.optim.SGD(param, lr=cfg.config['lr'])
lr_scheduler = ReduceLROnPlateau(optimizer, 'max', factor=cfg.config['lr_decay'], patience=cfg.config['lr_decay_patience'])

lr_scheduler = None

criterion = nn.MSELoss()


#trainer 
model.apply(initialize_weights)
trainer = UNetTrainer(model=model, optimizer=optimizer, criterion=criterion, cfg=cfg.config, logger=logger, 
                    data_loader=data_loader, lr_scheduler=lr_scheduler)

trainer.train()
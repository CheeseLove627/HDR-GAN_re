from trainer.trainer import Trainer
import torch
import os
import random
import matplotlib.pyplot as plt
from utils.util import ensure_dir


class UNetTrainer(Trainer):
    def __init__(self, model, optimizer, criterion, cfg, logger, data_loader, valid_data_loader=None, lr_scheduler=None):
        super().__init__(model=model, optimizer=optimizer, criterion=criterion, cfg=cfg, logger=logger)
        self.data_loader = data_loader
        self.valid_data_loader = valid_data_loader
        self.lr_scheduler = lr_scheduler
        self.do_validation = self.valid_data_loader is not None
        self.device = 'cuda:0' if cfg['cuda'] else 'cpu'
        self.log_step = cfg['log_step']
        # how often to run inference+save (in epochs)
        self.sample_interval = cfg.get('sample_interval', 5)
        # folder to save inference samples
        self.sample_dir = os.path.join(self.save_dir, 'samples') if hasattr(self, 'save_dir') else './samples'
        ensure_dir(self.sample_dir)

    def _train_epoch(self, epoch):
        self.model.train()
        total_loss = 0 
        for idx, src in enumerate(self.data_loader):
            # move to device if tensor
            if isinstance(src, torch.Tensor):
                src = src.to(self.device)

            # self.optimizer.zero_grad()
            # output = self.model(src)
            # loss = self.criterion(output, src)
            # loss.backward()
            # self.optimizer.step()
            # 在每个 batch 后
            self.optimizer.zero_grad()
            output = self.model(src)
            loss = self.criterion(output, src)

            # 检查 loss 是否为 finite
            if not torch.isfinite(loss):
                self.logger.error(f"Non-finite loss detected at epoch {epoch}, batch {idx}. "
                                f"loss={loss}, input_min={src.min().item()}, input_max={src.max().item()}")
                # optional: save batch and exit or skip batch
                raise ValueError("Non-finite loss")

            loss.backward()

            # clip grads
            max_norm = self.cfg.get('max_grad_norm', 5.0) if isinstance(self.cfg, dict) else 5.0
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm)

            self.optimizer.step()


            total_loss += loss.item()
            if idx % self.log_step == 0:
                self.logger.info('Train Epoch: {}, {}/{} ({:.0f}%), Loss: {:.6f}'.format(epoch, 
                            idx, 
                            len(self.data_loader), 
                            idx * 100 / len(self.data_loader), 
                            loss.item()
                            ))

        mean_loss = total_loss / len(self.data_loader) if len(self.data_loader) > 0 else float('nan')
        self.logger.info('Train Epoch: {}, total Loss: {:.6f}, mean Loss: {:.6f}'.format(
                epoch,
                total_loss, 
                mean_loss
                ))

        # 每隔 self.sample_interval 个 epoch 随机选一个 batch 做推理并保存图像
        try:
            if self.sample_interval > 0 and epoch % self.sample_interval == 0 and len(self.data_loader) > 0:
                rand_idx = random.randrange(len(self.data_loader))
                batch = self.data_loader[rand_idx]
                # batch may be tensor on cpu; move to device
                if isinstance(batch, torch.Tensor):
                    batch_dev = batch.to(self.device)
                else:
                    batch_dev = batch
                self._save_inference_sample(epoch, rand_idx, batch_dev)
        except Exception as e:
            self.logger.debug(f"Failed to save inference sample: {e}")

        # if self.do_validation:
        #     self.logger.debug("start validation")
        #     val_loss = self._valid_epoch()
        # self.logger.info('Train Epoch: {}, validation loss is : {:.3f}'.format(epoch, val_loss))
        
        if self.lr_scheduler is not None:
            self.lr_scheduler.step(mean_loss)
        return mean_loss, None

    def _save_inference_sample(self, epoch: int, batch_idx: int, batch: torch.Tensor):
        """
        Run model inference on `batch` (tensor) and save visualization images to disk.
        Saves input, output and difference for the first sample in the batch.
        """
        self.model.eval()
        try:
            with torch.no_grad():
                inp = batch[0].unsqueeze(0) if batch.ndim == 4 else batch
                inp = inp.to(self.device) if isinstance(inp, torch.Tensor) else inp
                out = self.model(inp)

            # move to cpu and numpy
            inp_cpu = inp.detach().cpu()
            out_cpu = out.detach().cpu()

            # prepare save path
            fname = os.path.join(self.sample_dir, f'epoch_{epoch:04d}_batch_{batch_idx}.png')

            # create a figure: show up to first 6 channels as a grid with input, output, diff
            channels = inp_cpu.size(1)
            display_ch = min(6, channels)
            ncols = display_ch
            fig, axes = plt.subplots(3, ncols, figsize=(3 * ncols, 3 * 3))
            for c in range(display_ch):
                # input
                ax_in = axes[0, c]
                ax_in.imshow(inp_cpu[0, c].cpu().numpy(), cmap='gray')
                ax_in.set_title(f'In ch{c}')
                ax_in.axis('off')

                # output
                ax_out = axes[1, c]
                ax_out.imshow(out_cpu[0, c].cpu().numpy(), cmap='gray')
                ax_out.set_title(f'Out ch{c}')
                ax_out.axis('off')

                # diff
                ax_diff = axes[2, c]
                diff = inp_cpu[0, c] - out_cpu[0, c]
                ax_diff.imshow(diff.cpu().numpy(), cmap='bwr')
                ax_diff.set_title(f'Diff ch{c}')
                ax_diff.axis('off')

            plt.tight_layout()
            plt.savefig(fname)
            plt.close(fig)
            self.logger.info(f"Saved inference sample: {fname}")
        except Exception as e:
            self.logger.debug(f"Error during saving inference sample: {e}")
        finally:
            self.model.train()

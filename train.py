import os
import torch
import random
import numpy as np
from tqdm import tqdm
import argparse
from datetime import timedelta
import matplotlib.pyplot as plt

from torch import nn
from torch.utils.data import DataLoader
from accelerate import Accelerator, InitProcessGroupKwargs
from accelerate.utils import DistributedDataParallelKwargs
from torch.utils.tensorboard import SummaryWriter

from PIL import Image
import cv2

from core.datasets import *
from core.utils import *
from core.HiSAM import HiSAM2


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class DynamicBalancedSegmentationDataset(torch.utils.data.Dataset):
    def __init__(self, root_dir='./data', domain='train', transform=None):
        self.image_dir = os.path.join(root_dir, domain, 'image')
        self.mask_dir = os.path.join(root_dir, domain, 'mask')

        if transform is None:
            transform = CustomCompose([
                ColorJitter(),
                RandomRotate(),
                LargeScaleJitter(),
                ToTensor()
            ])
        else:
            transform = None
        self.transform = transform

        postfixes = (".png", ".jpg", ".jpeg")
        self.all_files = sorted([
            fname for fname in os.listdir(self.image_dir)
            if fname.endswith(postfixes)
        ])
        self.image_paths = [os.path.join(self.image_dir, f) for f in self.all_files]
        self.mask_paths = [os.path.join(self.mask_dir, f) for f in self.all_files]

        self.positive_samples = []
        self.negative_samples = []
        for img_path, mask_path in zip(self.image_paths, self.mask_paths):
            mask = np.array(Image.open(mask_path))
            if np.any(mask == 1):
                self.positive_samples.append((img_path, mask_path))
            else:
                self.negative_samples.append((img_path, mask_path))

        self.samples = []
        self.refresh()

        if domain in ['train_random', 'test1', 'test2']:
            self.samples = random.sample(self.positive_samples, 100)
            self.transform = None
            print(f"Using {len(self.samples)} positive samples for {domain} dataset.")

    def refresh(self):
        min_len = min(len(self.positive_samples), len(self.negative_samples))
        pos_sampled = random.sample(self.positive_samples, min_len)
        neg_sampled = random.sample(self.negative_samples, min_len)
        self.samples = pos_sampled + neg_sampled
        random.shuffle(self.samples)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, mask_path = self.samples[idx]
        image = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
        mask = np.array(Image.open(mask_path))

        if self.transform is not None:
            image, mask = self.transform(image, mask)

        return image, mask


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch_size', type=int)
    parser.add_argument('--epoch', type=int)
    parser.add_argument('--val_freq', type=int)
    parser.add_argument('--adapter', action='store_true')
    parser.add_argument('--lora', action='store_true')
    parser.add_argument('--dora', action='store_true')
    parser.add_argument('--sync', action='store_true')
    args = parser.parse_args()

    set_seed(23)
    os.environ["USE_ADAPTER"] = str(args.adapter).lower()

    accelerator = Accelerator(
        device_placement=True,
        kwargs_handlers=[
            DistributedDataParallelKwargs(find_unused_parameters=True, static_graph=True),
            InitProcessGroupKwargs(timeout=timedelta(days=2))
        ]
    )
    if accelerator.is_main_process:
        print(f"Precision: {accelerator.mixed_precision}, DDP Type: {accelerator.distributed_type}")

    model = HiSAM2(model_name='HiSAM2.1_L')
    if args.lora or args.dora:
        model.image_encoder = get_lora(model.image_encoder, args.dora)

    model.train()
    save_path = './experiments/SAM2.1'
    os.makedirs(save_path, exist_ok=True)
    writer = SummaryWriter(save_path) if accelerator.is_main_process else None

    train_dataset = DynamicBalancedSegmentationDataset('./data', 'train')
    val_dataset = DynamicBalancedSegmentationDataset('./data', 'train_random')

    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=4)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.999))

    if args.sync:
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)

    model, optimizer = accelerator.prepare(model, optimizer)

    best_iou, step = 0, 0
    train_losses = []
    val_scores = []

    for epoch in range(args.epoch):
        train_dataset.refresh()
        train_loader = DataLoader(
            train_dataset, batch_size=args.batch_size, shuffle=True,
            num_workers=4, pin_memory=True
        )
        train_loader = accelerator.prepare(train_loader)

        for images, masks in tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epoch}"):
            with accelerator.accumulate(model):
                step += 1
                images = images.to(accelerator.device)
                masks = (masks * 255).to(accelerator.device).long()

                up_pred, iou_pred, hr_pred, hr_iou = model(images)

                lf, ld = loss_masks(up_pred, masks / 255., len(up_pred))
                lfh, ldh = loss_masks(hr_pred, masks / 255., len(up_pred))
                lmse = loss_iou_mse(iou_pred, up_pred, masks)
                lmseh = loss_iou_mse(hr_iou, hr_pred, masks)

                loss = lf * 20 + ld + lmse # + lfh * 20 + ldh + lmseh
                print(f"[Step {step}] Loss: {loss.item():.4f}, LF: {lf.item():.4f}, LD: {ld.item():.4f}, ")
                train_losses.append(loss.item())

                optimizer.zero_grad()
                accelerator.backward(loss)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                if step % args.val_freq == 0:
                    accelerator.wait_for_everyone()
                    model.eval()
                    if accelerator.is_main_process:
                        unwrapped = accelerator.unwrap_model(model)
                        # fgIoU, F1 = evaluate_model(unwrapped, val_loader)
                        fgIoU = evaluate_model(unwrapped, val_loader)
                        print(fgIoU)
                        val_scores.append((step, fgIoU[1]))

                        torch.save(unwrapped.state_dict(), os.path.join(save_path, "last.pth"))
                        if fgIoU[1] > best_iou:
                            best_iou = fgIoU[1]
                            torch.save(unwrapped.state_dict(), os.path.join(save_path, "best.pth"))
                            print(f"[Best Updated] fgIoU: {best_iou:.4f}")
                        else:
                            print(f"[Validation] fgIoU: {fgIoU[1]:.4f}, Best fgIoU: {best_iou:.4f}")

                        fig, ax1 = plt.subplots(figsize=(10, 5))
                        ax1.plot(range(1, len(train_losses)+1), train_losses, label='Train Loss', color='tab:blue')
                        ax1.set_xlabel("Step")
                        ax1.set_ylabel("Train Loss", color='tab:blue')
                        ax1.tick_params(axis='y', labelcolor='tab:blue')
                        ax1.grid(True)

                        ax2 = ax1.twinx()
                        val_x, val_y = zip(*val_scores)
                        ax2.plot(val_x, val_y, label='fgIoU', color='tab:orange')
                        ax2.set_ylabel("fgIoU", color='tab:orange')
                        ax2.tick_params(axis='y', labelcolor='tab:orange')

                        plt.title("Training Curve (Loss vs fgIoU)")
                        plt.tight_layout()
                        plt.savefig(os.path.join(save_path, 'curve.png'))
                        plt.close()

                    model.train()

    # Save training curve
    if accelerator.is_main_process:
        fig, ax1 = plt.subplots(figsize=(10, 5))
        ax1.plot(range(1, len(train_losses)+1), train_losses, label='Train Loss', color='tab:blue')
        ax1.set_xlabel("Step")
        ax1.set_ylabel("Train Loss", color='tab:blue')
        ax1.tick_params(axis='y', labelcolor='tab:blue')
        ax1.grid(True)

        if val_scores:
            ax2 = ax1.twinx()
            val_x, val_y = zip(*val_scores)
            ax2.plot(val_x, val_y, label='fgIoU', color='tab:orange')
            ax2.set_ylabel("fgIoU", color='tab:orange')
            ax2.tick_params(axis='y', labelcolor='tab:orange')

        plt.title("Training Curve (Loss vs fgIoU)")
        plt.tight_layout()
        plt.savefig(os.path.join(save_path, 'curve.png'))
        plt.close()

    if accelerator.is_main_process and writer:
        writer.close()


if __name__ == "__main__":
    main()

import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================
# Squeeze Excitation Block
# ============================================================

class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )

    def forward(self, x):

        b, c, _, _ = x.shape

        y = self.pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)

        return x * y


# ============================================================
# Residual Dilated Block
# ============================================================

class SEResidualDilatedBlock(nn.Module):

    def __init__(self,
                 in_ch,
                 out_ch,
                 dilation=1):

        super().__init__()

        self.conv1 = nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size=3,
            padding=dilation,
            dilation=dilation
        )

        self.bn1 = nn.BatchNorm2d(out_ch)

        self.conv2 = nn.Conv2d(
            out_ch,
            out_ch,
            kernel_size=3,
            padding=dilation,
            dilation=dilation
        )

        self.bn2 = nn.BatchNorm2d(out_ch)

        self.se = SEBlock(out_ch)

        self.shortcut = nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size=1
        )

    def forward(self, x):

        identity = self.shortcut(x)

        out = F.relu(self.bn1(self.conv1(x)))

        out = self.bn2(self.conv2(out))

        out = self.se(out)

        out += identity

        return F.relu(out)


# ============================================================
# Decoder Block
# ============================================================

class DecoderBlock(nn.Module):

    def __init__(self, in_ch, skip_ch, out_ch):

        super().__init__()

        self.conv1 = nn.Conv2d(
            in_ch + skip_ch,
            out_ch,
            3,
            padding=1
        )

        self.bn1 = nn.BatchNorm2d(out_ch)

        self.conv2 = nn.Conv2d(
            out_ch,
            out_ch,
            3,
            padding=1
        )

        self.bn2 = nn.BatchNorm2d(out_ch)

    def forward(self, x, skip):

        x = F.interpolate(
            x,
            size=skip.shape[2:],
            mode="bilinear",
            align_corners=False
        )

        x = torch.cat([x, skip], dim=1)

        x = F.relu(self.bn1(self.conv1(x)))

        x = F.relu(self.bn2(self.conv2(x)))

        return x


# ============================================================
# SRADEN Network
# ============================================================

class SRADEN(nn.Module):

    def __init__(self, num_classes=3):

        super().__init__()

        self.enc1 = SEResidualDilatedBlock(
            1,
            64,
            dilation=1
        )

        self.enc2 = SEResidualDilatedBlock(
            64,
            128,
            dilation=2
        )

        self.enc3 = SEResidualDilatedBlock(
            128,
            256,
            dilation=4
        )

        self.pool = nn.MaxPool2d(2)

        self.bottleneck = SEResidualDilatedBlock(
            256,
            512,
            dilation=4
        )

        self.dec3 = DecoderBlock(
            512,
            256,
            256
        )

        self.dec2 = DecoderBlock(
            256,
            128,
            128
        )

        self.dec1 = DecoderBlock(
            128,
            64,
            64
        )

        self.final = nn.Conv2d(
            64,
            num_classes,
            kernel_size=1
        )

    def forward(self, x):

        e1 = self.enc1(x)

        p1 = self.pool(e1)

        e2 = self.enc2(p1)

        p2 = self.pool(e2)

        e3 = self.enc3(p2)

        p3 = self.pool(e3)

        b = self.bottleneck(p3)

        d3 = self.dec3(b, e3)

        d2 = self.dec2(d3, e2)

        d1 = self.dec1(d2, e1)

        out = self.final(d1)

        return out


# ============================================================
# Dice Loss
# ============================================================

class DiceLoss(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, pred, target):

        pred = torch.softmax(pred, dim=1)

        target = F.one_hot(
            target,
            pred.shape[1]
        ).permute(0,3,1,2).float()

        smooth = 1e-6

        inter = (pred * target).sum()

        union = pred.sum() + target.sum()

        dice = (2 * inter + smooth) / \
               (union + smooth)

        return 1 - dice


# ============================================================
# Focal Loss
# ============================================================

class FocalLoss(nn.Module):

    def __init__(
            self,
            alpha=0.25,
            gamma=2):

        super().__init__()

        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):

        ce = F.cross_entropy(
            logits,
            targets,
            reduction='none'
        )

        pt = torch.exp(-ce)

        focal = self.alpha * \
                (1-pt)**self.gamma * ce

        return focal.mean()


# ============================================================
# Composite Dice Focal Loss
# ============================================================

class DiceFocalLoss(nn.Module):

    def __init__(self):

        super().__init__()

        self.dice = DiceLoss()

        self.focal = FocalLoss()

    def forward(self, pred, target):

        d = self.dice(pred, target)

        f = self.focal(pred, target)

        return 0.5*d + 0.5*f


# ============================================================
# Model
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

model = SRADEN(
    num_classes=3
).to(device)

criterion = DiceFocalLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-4,
    weight_decay=1e-5
)

print(model)
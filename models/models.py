import torch
import torch.nn as nn
import torch.nn.functional as F

class BaselineCNN(nn.Module):
    """Standard CNN architecture with 4 convolutional layers."""
    def __init__(self, num_classes=4):
        super(BaselineCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        
        self.fc1 = nn.Linear(128 * 8 * 8, 512)
        self.fc2 = nn.Linear(512, num_classes)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = self.pool(F.relu(self.conv4(x)))
        x = x.view(-1, 128 * 8 * 8)
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.fc2(x)
        return x

class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(DepthwiseSeparableConv, self).__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size=3, 
                                   stride=stride, padding=1, groups=in_channels, bias=False)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class LiteCNNBackbone(nn.Module):
    """Optimized lightweight CNN returning feature vectors."""
    def __init__(self, out_features=128):
        super(LiteCNNBackbone, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True)
        )
        self.layer1 = DepthwiseSeparableConv(16, 32, stride=2)
        self.layer2 = DepthwiseSeparableConv(32, 64, stride=2)
        self.layer3 = DepthwiseSeparableConv(64, out_features, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x):
        x = self.conv1(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        return x

class NoiseAwareLiteCNN(nn.Module):
    """
    Novel Architecture: Combines a LiteCNN feature extractor with a 
    Noise-Aware branch that evaluates signal reliability.
    """
    def __init__(self, num_classes=4):
        super(NoiseAwareLiteCNN, self).__init__()
        # 1. Main RF Feature Extractor
        self.backbone = LiteCNNBackbone(out_features=128)
        self.classifier = nn.Linear(128, num_classes)
        
        # 2. Hand-crafted Noise Feature Branch
        # We extract 4 statistical features from the spectrogram directly
        self.noise_fc1 = nn.Linear(4, 16)
        self.noise_fc2 = nn.Linear(16, 1) # Outputs a noise confidence penalty (0 to 1)

    def extract_noise_features(self, x):
        """
        Extracts hand-crafted features proxying 'Environmental Noise'.
        Assumes input is a spectrogram (Batch, Channel, Freq, Time).
        """
        B, C, H, W = x.size()
        # Look at the top 25% of the frequency band (often dominated by out-of-band noise)
        top_band = x[:, :, int(H*0.75):, :]
        
        # Feature 1 & 2: Mean and Variance of the high-frequency band
        feat1 = top_band.mean(dim=[1,2,3]).unsqueeze(1)
        feat2 = top_band.std(dim=[1,2,3]).unsqueeze(1)
        
        # Feature 3 & 4: Overall signal energy variance (burstiness)
        feat3 = x.mean(dim=[1,2,3]).unsqueeze(1)
        feat4 = x.std(dim=[1,2,3]).unsqueeze(1)
        
        return torch.cat([feat1, feat2, feat3, feat4], dim=1)

    def forward(self, x, return_penalty=False):
        # --- Pathway A: Drone Feature Extraction ---
        deep_features = self.backbone(x)
        base_logits = self.classifier(deep_features)
        
        # --- Pathway B: Noise Evaluation ---
        noise_feats = self.extract_noise_features(x)
        n = F.relu(self.noise_fc1(noise_feats))
        noise_penalty = torch.sigmoid(self.noise_fc2(n)) # Scalar [0, 1]
        
        # --- Fusion Head ---
        # If noise_penalty is high (close to 1), we scale down the logits
        # This pushes the softmax probabilities closer to uniform, reflecting uncertainty
        fused_logits = base_logits * (1.0 - 0.5 * noise_penalty)
        
        if return_penalty:
            return fused_logits, noise_penalty
        return fused_logits

def get_model_size(model):
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    return (param_size + buffer_size) / 1024**2

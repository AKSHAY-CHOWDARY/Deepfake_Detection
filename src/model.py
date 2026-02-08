import torch
import torch.nn as nn
from torchvision import models
import torch.nn.functional as F

class FrozenCNN(nn.Module):
    def __init__(self, ckpt_path):
        super().__init__()
        backbone = models.densenet121(pretrained=False)
        backbone.classifier = nn.Identity()
        backbone.load_state_dict(torch.load(ckpt_path), strict=False)

        for param in backbone.parameters():
            param.requires_grad = False

        self.backbone = backbone

    def forward(self, x, return_spatial=False):
        if return_spatial:
            # (B, 1024, H, W)
            return self.backbone.features(x)
        else:
            # global pooled (B, 1024)
            return self.backbone(x)



class CNN_LSTM(nn.Module):
    def __init__(self, cnn, hidden_dim=256):
        super().__init__()
        self.cnn = cnn
        self.lstm = nn.LSTM(
            input_size=1024,
            hidden_size=hidden_dim,
            batch_first=True
        )
        self.classifier = nn.Linear(hidden_dim, 2)

    def forward(self, x):
        B, T, C, H, W = x.shape
        x = x.view(B*T, C, H, W)

        with torch.no_grad():
            features = self.cnn(x)

        features = features.view(B, T, -1)
        _, (h_n, _) = self.lstm(features)
        return self.classifier(h_n[-1])



class CNN_Attention(nn.Module):
    def __init__(self, cnn, feature_dim=1024):
        super().__init__()
        self.cnn = cnn

        # Attention network
        self.attention_fc = nn.Linear(feature_dim, 1)

        # Final classifier
        self.classifier = nn.Linear(feature_dim, 2)

    def forward(self, x):
        """
        x: (B, T, C, H, W)
        """
        B, T, C, H, W = x.shape
        x = x.view(B * T, C, H, W)

        with torch.no_grad():
            features = self.cnn(x)  # (B*T, 1024)

        features = features.view(B, T, -1)  # (B, T, 1024)

        # Compute attention weights
        attn_scores = self.attention_fc(features).squeeze(-1)  # (B, T)
        attn_weights = F.softmax(attn_scores, dim=1)  # (B, T)

        # Weighted sum of features
        video_embedding = torch.sum(
            features * attn_weights.unsqueeze(-1),
            dim=1
        )  # (B, 1024)

        return self.classifier(video_embedding), attn_weights
    

class PrototypeLayer(nn.Module):
    def __init__(self, num_prototypes=20, feature_dim=1024):
        super().__init__()
        self.prototypes = nn.Parameter(
            torch.randn(num_prototypes, feature_dim)
        )

    def forward(self, features):
        """
        features: (B, T, D)
        returns: (B, T, K) similarity scores
        """
        # Normalize for cosine similarity
        features_norm = F.normalize(features, dim=-1)
        prototypes_norm = F.normalize(self.prototypes, dim=-1)

        # (B, T, D) x (D, K) → (B, T, K)
        similarity = torch.matmul(
            features_norm,
            prototypes_norm.T
        )

        return similarity


class SpatialPrototypeLayer(nn.Module):
    def __init__(self, num_prototypes=20, channels=1024):
        super().__init__()
        self.prototypes = nn.Parameter(
            torch.randn(num_prototypes, channels)
        )

    def forward(self, feature_maps):
        """
        feature_maps: (B, T, C, H, W)
        returns:
            similarity_maps: (B, T, K, H, W)
            proto_scores:    (B, T, K)
        """
        B, T, C, H, W = feature_maps.shape

        # Normalize
        fmap = F.normalize(feature_maps, dim=2)
        proto = F.normalize(self.prototypes, dim=1)

        # (B,T,C,H,W) · (K,C) → (B,T,K,H,W)
        sim_maps = torch.einsum(
            'btchw,kc->btkhw',
            fmap,
            proto
        )

        # Spatial pooling (ExplaNET-style)
        proto_scores = sim_maps.mean(dim=(-1, -2))

        return sim_maps, proto_scores


class CNN_Proto_Attention(nn.Module):
    def __init__(self, cnn, num_prototypes=20):
        super().__init__()
        self.cnn = cnn
        self.proto_layer = SpatialPrototypeLayer(
            num_prototypes=num_prototypes,
            channels=1024
        )

        self.attention_fc = nn.Linear(num_prototypes, 1)
        self.classifier = nn.Linear(num_prototypes, 2)

    def forward(self, x):
        """
        x: (B, T, C, H, W)
        """
        B, T, C, H, W = x.shape
        x = x.view(B * T, C, H, W)

        with torch.no_grad():
            fmap = self.cnn(x, return_spatial=True)

        _, C, Hf, Wf = fmap.shape
        fmap = fmap.view(B, T, C, Hf, Wf)

        # Spatial prototype similarity
        sim_maps, proto_scores = self.proto_layer(fmap)  # (B,T,K)

        # Temporal attention
        attn_scores = self.attention_fc(proto_scores).squeeze(-1)
        attn_weights = F.softmax(attn_scores, dim=1)

        # Temporal aggregation
        video_proto = torch.sum(
            proto_scores * attn_weights.unsqueeze(-1),
            dim=1
        )

        return self.classifier(video_proto), attn_weights, sim_maps

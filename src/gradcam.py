import torch
import torch.nn.functional as F

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        # Forward hook
        target_layer.register_forward_hook(self._save_activation)

        # Correct backward hook (PyTorch-safe)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate(self, score):
        """
        Generates Grad-CAM heatmap
        """
        gradients = self.gradients          # [B, C, H, W]
        activations = self.activations      # [B, C, H, W]

        if gradients is None or activations is None:
            raise RuntimeError(
                "Grad-CAM failed: gradients or activations are None"
            )

        # Global average pooling of gradients
        weights = gradients.mean(dim=(2, 3), keepdim=True)

        # Weighted sum of activations
        cam = (weights * activations).sum(dim=1)

        cam = F.relu(cam)

        # Normalize
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)

        return cam

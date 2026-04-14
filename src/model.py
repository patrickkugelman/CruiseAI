"""
NVIDIA DAVE-2 Architecture with Dropout
"""
import torch
import torch.nn as nn


class CruisePilot(nn.Module):
    """
    NVIDIA DAVE-2 inspired architecture
    Input: 3x66x200 RGB image
    Output: Single steering angle (radians)
    """
    
    def __init__(self):
        super(CruisePilot, self).__init__()
        
        # Convolutional feature extractor
        self.features = nn.Sequential(
            # Conv1: 3 → 24
            nn.Conv2d(3, 24, kernel_size=5, stride=2),
            nn.ELU(),
            
            # Conv2: 24 → 36
            nn.Conv2d(24, 36, kernel_size=5, stride=2),
            nn.ELU(),
            nn.Dropout2d(0.2),  # Light dropout after conv
            
            # Conv3: 36 → 48
            nn.Conv2d(36, 48, kernel_size=5, stride=2),
            nn.ELU(),
            
            # Conv4: 48 → 64
            nn.Conv2d(48, 64, kernel_size=3),
            nn.ELU(),
            
            # Conv5: 64 → 64
            nn.Conv2d(64, 64, kernel_size=3),
            nn.ELU(),
            nn.Dropout2d(0.2),  # Light dropout after conv
        )
        
        # Fully connected decision layers
        self.classifier = nn.Sequential(
            nn.Flatten(),
            
            # Strong dropout after flatten (prevents overfitting)
            nn.Dropout(0.5),
            
            # FC1: 1152 → 100
            nn.Linear(64 * 1 * 18, 100),
            nn.ELU(),
            nn.Dropout(0.4),
            
            # FC2: 100 → 50
            nn.Linear(100, 50),
            nn.ELU(),
            nn.Dropout(0.3),
            
            # FC3: 50 → 10
            nn.Linear(50, 10),
            nn.ELU(),
            
            # Output: 10 → 1 (steering angle)
            nn.Linear(10, 1)
        )
    
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Input tensor (batch_size, 3, 66, 200)
        
        Returns:
            Steering angle in radians (batch_size, 1)
        """
        x = self.features(x)
        x = self.classifier(x)
        return x


def count_parameters(model):
    """Count trainable parameters"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Test model
    model = CruisePilot()
    print(f"Model parameters: {count_parameters(model):,}")
    
    # Test forward pass
    dummy_input = torch.randn(1, 3, 66, 200)
    output = model(dummy_input)
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output value: {output.item():.4f} radians ({output.item() * 57.2958:.2f} degrees)")
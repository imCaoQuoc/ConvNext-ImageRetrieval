"""
ConvNext Model for Feature Extraction
This module handles loading and using ConvNext for extracting image features
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np
from typing import List, Tuple, Optional
import os

# Import ConvNext from local architecture file
from convnext_architecture import (
    ConvNeXt,
    convnext_tiny,
    convnext_small,
    convnext_base,
    convnext_large
)

class ConvNextFeatureExtractor:
    """
    Feature extractor using ConvNext model for image retrieval
    """
    
    def __init__(self, model_name='tiny', pretrained=True, device='cuda' if torch.cuda.is_available() else 'cpu'):
        """
        Initialize ConvNext feature extractor
        
        Args:
            model_name: Size of ConvNext model ('tiny', 'small', 'base', 'large')
            pretrained: Whether to use pretrained weights
            device: Device to run model on
        """
        self.device = device
        self.model_name = model_name
        
        # Initialize model based on size
        self.model = self._load_model(model_name, pretrained)
        self.model = self.model.to(device)
        self.model.eval()
        
        # Define image preprocessing
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
    def _load_model(self, model_name: str, pretrained: bool) -> nn.Module:
        """
        Load ConvNext model based on specified size
        """
        model_loaders = {
            'tiny': convnext_tiny,
            'small': convnext_small,
            'base': convnext_base,
            'large': convnext_large
        }
        
        if model_name not in model_loaders:
            raise ValueError(f"Model {model_name} not supported. Choose from {list(model_loaders.keys())}")
        
        # Load model with or without pretrained weights
        print(f"Loading ConvNext-{model_name} model...")
        model = model_loaders[model_name](pretrained=pretrained)
        
        if pretrained:
            print("Pretrained weights loaded successfully!")
        
        return model
    
    def extract_features(self, image: Image.Image) -> np.ndarray:
        """
        Extract features from a single image
        
        Args:
            image: PIL Image object
            
        Returns:
            Feature vector as numpy array
        """
        # Preprocess image
        img_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Extract features
        with torch.no_grad():
            features = self.model.forward_features(img_tensor)
            features = features.cpu().numpy().flatten()
        
        return features
    
    def extract_features_batch(self, images: List[Image.Image], batch_size: int = 32) -> np.ndarray:
        """
        Extract features from multiple images in batches
        
        Args:
            images: List of PIL Image objects
            batch_size: Batch size for processing
            
        Returns:
            Feature matrix as numpy array (n_images x feature_dim)
        """
        features_list = []
        
        for i in range(0, len(images), batch_size):
            batch_images = images[i:i+batch_size]
            
            # Preprocess batch
            batch_tensors = torch.stack([
                self.transform(img) for img in batch_images
            ]).to(self.device)
            
            # Extract features
            with torch.no_grad():
                batch_features = self.model.forward_features(batch_tensors)
                batch_features = batch_features.cpu().numpy()
            
            features_list.append(batch_features)
        
        # Concatenate all features
        all_features = np.vstack(features_list)
        
        return all_features
    
    def extract_features_from_path(self, image_path: str) -> np.ndarray:
        """
        Extract features from an image file
        
        Args:
            image_path: Path to image file
            
        Returns:
            Feature vector as numpy array
        """
        image = Image.open(image_path).convert('RGB')
        return self.extract_features(image)
    
    def extract_features_from_directory(self, directory_path: str, 
                                       extensions: Tuple[str] = ('.jpg', '.jpeg', '.png'),
                                       batch_size: int = 32) -> Tuple[np.ndarray, List[str]]:
        """
        Extract features from all images in a directory
        
        Args:
            directory_path: Path to directory containing images
            extensions: Tuple of valid image extensions
            batch_size: Batch size for processing
            
        Returns:
            Tuple of (feature matrix, list of image paths)
        """
        # Get all image paths
        image_paths = []
        for file in os.listdir(directory_path):
            if file.lower().endswith(extensions):
                image_paths.append(os.path.join(directory_path, file))
        
        print(f"Found {len(image_paths)} images in {directory_path}")
        
        # Load images
        images = []
        valid_paths = []
        for path in image_paths:
            try:
                img = Image.open(path).convert('RGB')
                images.append(img)
                valid_paths.append(path)
            except Exception as e:
                print(f"Error loading {path}: {e}")
        
        # Extract features
        if images:
            features = self.extract_features_batch(images, batch_size)
            return features, valid_paths
        else:
            return np.array([]), []


class ConvNextModel(nn.Module):
    """
    Wrapper class for ConvNext model to make it compatible with the retrieval system
    """
    
    def __init__(self, model_name='tiny', pretrained=True):
        super().__init__()
        self.extractor = ConvNextFeatureExtractor(model_name, pretrained)
        
    def forward(self, x):
        """
        Forward pass - not used directly, features extracted via extractor methods
        """
        return self.extractor.model(x)
    
    def get_features(self, image):
        """
        Get features from an image
        """
        if isinstance(image, str):
            return self.extractor.extract_features_from_path(image)
        else:
            return self.extractor.extract_features(image)
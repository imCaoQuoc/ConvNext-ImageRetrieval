"""
Image Retrieval System using ConvNext features and FAISS for similarity search
"""

import numpy as np
import faiss
import pickle
import os
from typing import List, Tuple, Optional, Dict
from PIL import Image
import torch
from convnext_model import ConvNextFeatureExtractor
import time


class ImageRetrievalSystem:
    """
    Complete image retrieval system using ConvNext features and FAISS indexing
    """
    
    def __init__(self, model_name: str = 'tiny', 
                 index_type: str = 'cosine',
                 device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        """
        Initialize the image retrieval system
        
        Args:
            model_name: ConvNext model size ('tiny', 'small', 'base', 'large')
            index_type: Type of similarity index ('cosine', 'l2')
            device: Device to run model on
        """
        self.model_name = model_name
        self.index_type = index_type
        self.device = device
        
        # Initialize feature extractor
        print(f"Initializing ConvNext-{model_name} feature extractor...")
        self.feature_extractor = ConvNextFeatureExtractor(model_name, pretrained=True, device=device)
        
        # Initialize FAISS index (will be created when building index)
        self.index = None
        self.image_paths = []
        self.features = None
        
    def build_index(self, data_path: str, 
                   save_index: bool = True,
                   index_save_path: str = 'index_data.pkl',
                   batch_size: int = 32) -> None:
        """
        Build FAISS index from images in a directory
        
        Args:
            data_path: Path to directory containing images
            save_index: Whether to save the index to disk
            index_save_path: Path to save index data
            batch_size: Batch size for feature extraction
        """
        print(f"Building index from images in {data_path}...")
        start_time = time.time()
        
        # Extract features from all images
        features, image_paths = self.feature_extractor.extract_features_from_directory(
            data_path, batch_size=batch_size
        )
        
        if len(features) == 0:
            raise ValueError(f"No valid images found in {data_path}")
        
        self.features = features
        self.image_paths = image_paths
        
        # Normalize features for cosine similarity
        if self.index_type == 'cosine':
            # L2 normalize features for cosine similarity
            faiss.normalize_L2(features)
        
        # Create FAISS index
        dimension = features.shape[1]
        
        if self.index_type == 'cosine':
            # Use Inner Product for cosine similarity (after L2 normalization)
            self.index = faiss.IndexFlatIP(dimension)
        else:  # L2 distance
            self.index = faiss.IndexFlatL2(dimension)
        
        # Add features to index
        self.index.add(features)
        
        print(f"Index built successfully!")
        print(f"Total images indexed: {len(self.image_paths)}")
        print(f"Feature dimension: {dimension}")
        print(f"Time taken: {time.time() - start_time:.2f} seconds")
        
        # Save index if requested
        if save_index:
            self.save_index(index_save_path)
    
    def save_index(self, save_path: str) -> None:
        """
        Save index data to disk
        
        Args:
            save_path: Path to save index data
        """
        index_data = {
            'index': faiss.serialize_index(self.index),
            'image_paths': self.image_paths,
            'features': self.features,
            'model_name': self.model_name,
            'index_type': self.index_type
        }
        
        with open(save_path, 'wb') as f:
            pickle.dump(index_data, f)
        
        print(f"Index saved to {save_path}")
    
    def load_index(self, load_path: str) -> None:
        """
        Load index data from disk
        
        Args:
            load_path: Path to load index data from
        """
        print(f"Loading index from {load_path}...")
        
        with open(load_path, 'rb') as f:
            index_data = pickle.load(f)
        
        self.index = faiss.deserialize_index(index_data['index'])
        self.image_paths = index_data['image_paths']
        self.features = index_data['features']
        self.model_name = index_data.get('model_name', self.model_name)
        self.index_type = index_data.get('index_type', self.index_type)
        
        print(f"Index loaded successfully!")
        print(f"Total images in index: {len(self.image_paths)}")
    
    def search_similar_images(self, query_image, 
                            k: int = 10,
                            exclude_self: bool = True) -> Dict:
        """
        Search for similar images given a query image
        
        Args:
            query_image: Query image (PIL Image, numpy array, or path to image)
            k: Number of similar images to retrieve
            exclude_self: Whether to exclude the query image from results
            
        Returns:
            Dictionary containing:
                - 'distances': Similarity scores
                - 'indices': Indices of similar images
                - 'paths': Paths to similar images
                - 'query_features': Features of query image
        """
        if self.index is None:
            raise ValueError("Index not built. Please build or load an index first.")
        
        # Extract features from query image
        if isinstance(query_image, str):
            # Path to image
            query_features = self.feature_extractor.extract_features_from_path(query_image)
        elif isinstance(query_image, Image.Image):
            # PIL Image
            query_features = self.feature_extractor.extract_features(query_image)
        elif isinstance(query_image, np.ndarray):
            # Already extracted features
            query_features = query_image
        else:
            raise ValueError("Query image must be a path, PIL Image, or numpy array")
        
        # Reshape for FAISS
        query_features = query_features.reshape(1, -1)
        
        # Normalize if using cosine similarity
        if self.index_type == 'cosine':
            faiss.normalize_L2(query_features)
        
        # Search in index
        k_search = min(k + 1 if exclude_self else k, len(self.image_paths))
        distances, indices = self.index.search(query_features, k_search)
        
        # Flatten results
        distances = distances[0]
        indices = indices[0]
        
        # Filter out invalid indices
        valid_mask = indices >= 0
        distances = distances[valid_mask]
        indices = indices[valid_mask]
        
        # Exclude self if requested and query is in database
        if exclude_self and len(distances) > 0:
            # Check if the first result is too similar (likely the same image)
            if self.index_type == 'cosine' and distances[0] > 0.99:
                distances = distances[1:]
                indices = indices[1:]
            elif self.index_type == 'l2' and distances[0] < 0.01:
                distances = distances[1:]
                indices = indices[1:]
        
        # Limit to k results
        distances = distances[:k]
        indices = indices[:k]
        
        # Get image paths
        retrieved_paths = [self.image_paths[idx] for idx in indices]
        
        return {
            'distances': distances,
            'indices': indices,
            'paths': retrieved_paths,
            'query_features': query_features[0]
        }
    
    def search_by_features(self, features: np.ndarray, 
                          k: int = 10) -> Dict:
        """
        Search for similar images given feature vector
        
        Args:
            features: Feature vector
            k: Number of similar images to retrieve
            
        Returns:
            Dictionary with search results
        """
        return self.search_similar_images(features, k, exclude_self=False)
    
    def get_image_features(self, image_path: str) -> Optional[np.ndarray]:
        """
        Get features for an image that's already in the index
        
        Args:
            image_path: Path to image
            
        Returns:
            Feature vector if image is in index, None otherwise
        """
        if image_path in self.image_paths:
            idx = self.image_paths.index(image_path)
            return self.features[idx]
        return None
    
    def compute_similarity(self, features1: np.ndarray, 
                          features2: np.ndarray) -> float:
        """
        Compute similarity between two feature vectors
        
        Args:
            features1: First feature vector
            features2: Second feature vector
            
        Returns:
            Similarity score
        """
        if self.index_type == 'cosine':
            # Normalize and compute cosine similarity
            features1_norm = features1 / np.linalg.norm(features1)
            features2_norm = features2 / np.linalg.norm(features2)
            return np.dot(features1_norm, features2_norm)
        else:  # L2 distance
            return -np.linalg.norm(features1 - features2)
    
    def get_statistics(self) -> Dict:
        """
        Get statistics about the index
        
        Returns:
            Dictionary with index statistics
        """
        if self.index is None:
            return {"status": "Index not built"}
        
        return {
            "total_images": len(self.image_paths),
            "feature_dimension": self.features.shape[1] if self.features is not None else 0,
            "index_type": self.index_type,
            "model_name": self.model_name,
            "device": self.device,
            "index_size_mb": self.features.nbytes / (1024 * 1024) if self.features is not None else 0
        }


def create_retrieval_system(data_path: str,
                           model_name: str = 'tiny',
                           index_type: str = 'cosine',
                           save_index: bool = True,
                           index_path: str = 'convnext_index.pkl') -> ImageRetrievalSystem:
    """
    Helper function to create and initialize a retrieval system
    
    Args:
        data_path: Path to image data directory
        model_name: ConvNext model size
        index_type: Type of similarity metric
        save_index: Whether to save the index
        index_path: Path to save/load index
        
    Returns:
        Initialized ImageRetrievalSystem
    """
    system = ImageRetrievalSystem(model_name=model_name, index_type=index_type)
    
    # Check if index already exists
    if os.path.exists(index_path):
        print(f"Loading existing index from {index_path}")
        system.load_index(index_path)
    else:
        print(f"Building new index from {data_path}")
        system.build_index(data_path, save_index=save_index, index_save_path=index_path)
    
    return system


if __name__ == "__main__":
    # Example usage
    data_path = "data/oxbuild_images-v1/"
    
    # Create retrieval system
    retrieval_system = create_retrieval_system(
        data_path=data_path,
        model_name='tiny',
        index_type='cosine'
    )
    
    # Get statistics
    stats = retrieval_system.get_statistics()
    print("\nSystem Statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
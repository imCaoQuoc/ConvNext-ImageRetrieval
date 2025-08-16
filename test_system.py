"""
Test script for ConvNext Image Retrieval System
"""

import os
import sys
import numpy as np
from PIL import Image
import torch
import time

# Import our modules
from convnext_model import ConvNextFeatureExtractor
from image_retrieval import ImageRetrievalSystem, create_retrieval_system


def test_feature_extraction():
    """Test ConvNext feature extraction"""
    print("\n" + "="*50)
    print("Testing ConvNext Feature Extraction")
    print("="*50)
    
    try:
        # Initialize feature extractor
        print("Initializing ConvNext-tiny feature extractor...")
        extractor = ConvNextFeatureExtractor(model_name='tiny', pretrained=False)
        
        # Create a dummy image
        dummy_image = Image.new('RGB', (224, 224), color='red')
        
        # Extract features
        print("Extracting features from dummy image...")
        features = extractor.extract_features(dummy_image)
        
        print(f">>> Feature extraction successful!")
        print(f"   Feature shape: {features.shape}")
        print(f"   Feature dtype: {features.dtype}")
        print(f"   Device: {extractor.device}")
        
        return True
        
    except Exception as e:
        print(f">>> Feature extraction failed: {str(e)}")
        return False


def test_retrieval_system():
    """Test the image retrieval system"""
    print("\n" + "="*50)
    print("Testing Image Retrieval System")
    print("="*50)
    
    try:
        # Initialize retrieval system
        print("Initializing retrieval system...")
        system = ImageRetrievalSystem(model_name='tiny', index_type='cosine')
        
        # Create dummy data
        print("Creating dummy image data...")
        dummy_images = []
        for i in range(10):
            # Create images with different colors
            color = (i * 25, 255 - i * 25, 128)
            img = Image.new('RGB', (224, 224), color=color)
            dummy_images.append(img)
        
        # Extract features
        print("Extracting features from dummy images...")
        features = system.feature_extractor.extract_features_batch(dummy_images, batch_size=5)
        
        # Build index
        print("Building FAISS index...")
        if system.index_type == 'cosine':
            import faiss
            faiss.normalize_L2(features)
        
        dimension = features.shape[1]
        if system.index_type == 'cosine':
            system.index = faiss.IndexFlatIP(dimension)
        else:
            system.index = faiss.IndexFlatL2(dimension)
        
        system.index.add(features)
        system.features = features
        system.image_paths = [f"dummy_image_{i}.jpg" for i in range(10)]
        
        # Test search
        print("Testing similarity search...")
        query_image = dummy_images[0]
        results = system.search_similar_images(query_image, k=5)
        
        print(f">>> Retrieval system test successful!")
        print(f"   Index size: {len(system.image_paths)} images")
        print(f"   Feature dimension: {dimension}")
        print(f"   Search results: {len(results['paths'])} images retrieved")
        print(f"   Top similarity scores: {results['distances'][:3]}")
        
        return True
        
    except Exception as e:
        print(f">>> Retrieval system test failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def test_with_real_data():
    """Test with real image data if available"""
    print("\n" + "="*50)
    print("Testing with Real Data")
    print("="*50)
    
    data_path = "data/oxbuild_images-v1/"
    
    if not os.path.exists(data_path):
        print(f">>> Data path not found: {data_path}")
        print("   Skipping real data test")
        return False
    
    try:
        # Get sample images
        image_files = [f for f in os.listdir(data_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))][:5]
        
        if not image_files:
            print(">>> No images found in data path")
            return False
        
        print(f"Found {len(image_files)} sample images")
        
        # Initialize system
        print("Initializing retrieval system with real data...")
        system = ImageRetrievalSystem(model_name='tiny', index_type='cosine')
        
        # Extract features from sample images
        print("Extracting features from sample images...")
        images = []
        paths = []
        
        for img_file in image_files:
            img_path = os.path.join(data_path, img_file)
            img = Image.open(img_path).convert('RGB')
            images.append(img)
            paths.append(img_path)
        
        features = system.feature_extractor.extract_features_batch(images, batch_size=5)
        
        # Build mini index
        print("Building index with sample data...")
        if system.index_type == 'cosine':
            import faiss
            faiss.normalize_L2(features)
        
        dimension = features.shape[1]
        if system.index_type == 'cosine':
            system.index = faiss.IndexFlatIP(dimension)
        else:
            system.index = faiss.IndexFlatL2(dimension)
        
        system.index.add(features)
        system.features = features
        system.image_paths = paths
        
        # Test search with first image
        print("Testing search with real image...")
        query_image = images[0]
        results = system.search_similar_images(query_image, k=3)
        
        print(f">>> Real data test successful!")
        print(f"   Query image: {os.path.basename(paths[0])}")
        print(f"   Retrieved images:")
        for i, (path, score) in enumerate(zip(results['paths'], results['distances'])):
            print(f"     {i+1}. {os.path.basename(path)} - Score: {score:.4f}")
        
        return True
        
    except Exception as e:
        print(f">>> Real data test failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def test_index_persistence():
    """Test saving and loading index"""
    print("\n" + "="*50)
    print("Testing Index Persistence")
    print("="*50)
    
    try:
        # Create a simple system with dummy data
        print("Creating system with dummy data...")
        system = ImageRetrievalSystem(model_name='tiny', index_type='cosine')
        
        # Create dummy features
        dummy_features = np.random.randn(5, 768).astype(np.float32)
        dummy_paths = [f"image_{i}.jpg" for i in range(5)]
        
        # Build index
        import faiss
        if system.index_type == 'cosine':
            faiss.normalize_L2(dummy_features)
            system.index = faiss.IndexFlatIP(768)
        else:
            system.index = faiss.IndexFlatL2(768)
        
        system.index.add(dummy_features)
        system.features = dummy_features
        system.image_paths = dummy_paths
        
        # Save index
        test_index_path = "test_index.pkl"
        print(f"Saving index to {test_index_path}...")
        system.save_index(test_index_path)
        
        # Create new system and load index
        print("Loading index in new system...")
        new_system = ImageRetrievalSystem(model_name='tiny', index_type='cosine')
        new_system.load_index(test_index_path)
        
        # Verify loaded data
        assert len(new_system.image_paths) == len(dummy_paths), "Path count mismatch"
        assert new_system.features.shape == dummy_features.shape, "Feature shape mismatch"
        
        print(f">>> Index persistence test successful!")
        print(f"   Saved and loaded {len(new_system.image_paths)} images")
        
        # Clean up
        if os.path.exists(test_index_path):
            os.remove(test_index_path)
            print(f"   Cleaned up test file: {test_index_path}")
        
        return True
        
    except Exception as e:
        print(f">>> Index persistence test failed: {str(e)}")
        return False


def main():
    """Run all tests"""
    print("\n" + "="*50)
    print("   ConvNext Image Retrieval System Test Suite")
    print("="*50)
    
    # Check PyTorch and CUDA
    print(f"\nSystem Information:")
    print(f"   PyTorch version: {torch.__version__}")
    print(f"   CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"   CUDA version: {torch.version.cuda}")
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
    
    # Run tests
    test_results = []
    
    # Test 1: Feature Extraction
    test_results.append(("Feature Extraction", test_feature_extraction()))
    
    # Test 2: Retrieval System
    test_results.append(("Retrieval System", test_retrieval_system()))
    
    # Test 3: Index Persistence
    test_results.append(("Index Persistence", test_index_persistence()))
    
    # Test 4: Real Data (if available)
    test_results.append(("Real Data", test_with_real_data()))
    
    # Summary
    print("\n" + "="*50)
    print("Test Summary")
    print("="*50)
    
    passed = sum(1 for _, result in test_results if result)
    total = len(test_results)
    
    for test_name, result in test_results:
        status = "PASSED" if result else "FAILED"
        print(f"{test_name:.<30} {status}")
    
    print(f"\nTotal: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n>>> All tests passed! The system is ready to use.")
        print("\nTo run the application:")
        print("  streamlit run app.py")
    else:
        print("\n>>> Some tests failed. Please check the error messages above.")
    
    return passed == total


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
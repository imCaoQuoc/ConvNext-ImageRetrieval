# ConvNext-based Image Retrieval System

A powerful image retrieval system that leverages ConvNext deep learning features and FAISS for efficient similarity search. Built with Streamlit for an intuitive user interface.

## 🌟 Features

- **State-of-the-art ConvNext Model**: Uses ConvNext architecture for robust feature extraction
- **Efficient Similarity Search**: FAISS indexing for fast retrieval from large image databases
- **Multiple Model Sizes**: Support for tiny, small, base, and large ConvNext models
- **Flexible Similarity Metrics**: Both cosine similarity and L2 distance supported
- **Interactive Web Interface**: User-friendly Streamlit application
- **Batch Processing**: Efficient batch feature extraction for large datasets
- **Index Persistence**: Save and load pre-built indices for quick startup

## 📁 Project Structure

```
ConvNext-ImageRetrieval/
├── app.py                 # Streamlit web application
├── convnext_model.py      # ConvNext feature extraction module
├── image_retrieval.py     # Image retrieval system with FAISS
├── requirements.txt       # Python dependencies
├── test_system.py        # Test script for the system
└── README.md             # This file
```

## 🚀 Installation

1. Clone the repository and navigate to the project folder:
```bash
cd ConvNext-ImageRetrieval
```

2. Install the required dependencies:
```bash
pip install -r requirements.txt
```

## 📊 Data Preparation

The system expects a directory containing images. By default, it looks for:
```
../Image-Retrieval/project/data/oxbuild_images-v1/
```

You can specify any directory containing `.jpg`, `.jpeg`, or `.png` images.

## 🎯 Usage

### Running the Streamlit Application

```bash
streamlit run app.py
```

This will open the web interface in your browser (typically at `http://localhost:8501`).

### Using the Application

1. **Build or Load Index**:
   - Use the sidebar to configure model settings
   - Click "Build Index" to create a new index from your image dataset
   - Or click "Load Index" if you have a previously saved index

2. **Search for Similar Images**:
   - **Upload Image**: Upload your own image to find similar ones
   - **Select from Dataset**: Choose an image from the indexed dataset
   - **Advanced Search**: Configure advanced search parameters

3. **View Results**:
   - See retrieved images with similarity scores
   - Export results as a text file

### Programmatic Usage

```python
from image_retrieval import create_retrieval_system
from PIL import Image

# Create or load retrieval system
system = create_retrieval_system(
    data_path="path/to/your/images",
    model_name='tiny',  # or 'small', 'base', 'large'
    index_type='cosine'  # or 'l2'
)

# Search with an image
query_image = Image.open("query.jpg")
results = system.search_similar_images(query_image, k=10)

# Access results
for path, score in zip(results['paths'], results['distances']):
    print(f"Image: {path}, Similarity: {score}")
```

## ⚙️ Configuration Options

### Model Sizes
- **tiny**: Fastest, least accurate (96-768 dims)
- **small**: Good balance (96-768 dims)
- **base**: Better accuracy (128-1024 dims)
- **large**: Best accuracy, slowest (192-1536 dims)

### Similarity Metrics
- **cosine**: Measures angular similarity (recommended)
- **l2**: Euclidean distance

## 🔧 Advanced Features

### Custom Feature Extraction

```python
from convnext_model import ConvNextFeatureExtractor

# Initialize extractor
extractor = ConvNextFeatureExtractor(model_name='tiny', pretrained=True)

# Extract features from an image
features = extractor.extract_features_from_path("image.jpg")

# Extract features from a directory
features, paths = extractor.extract_features_from_directory("path/to/images")
```

### Index Management

```python
# Save index
system.save_index("my_index.pkl")

# Load index
system.load_index("my_index.pkl")

# Get statistics
stats = system.get_statistics()
print(stats)
```

## 📈 Performance Tips

1. **Model Selection**: Start with 'tiny' for testing, use 'base' or 'large' for production
2. **Batch Size**: Adjust batch size based on available GPU memory
3. **Index Type**: Use cosine similarity for most image retrieval tasks
4. **Pre-built Indices**: Save indices after building to avoid recomputation

## 🛠️ Troubleshooting

### CUDA/GPU Issues
If you encounter CUDA errors, the system will automatically fall back to CPU. To force CPU usage:
```python
system = ImageRetrievalSystem(device='cpu')
```

### Memory Issues
For large datasets, consider:
- Using smaller batch sizes
- Using the 'tiny' model
- Processing images in chunks

### Path Issues
Ensure all paths are relative to the script location or use absolute paths.

## 📝 Requirements

- Python 3.8+
- PyTorch 1.13+
- CUDA (optional, for GPU acceleration)
- 4GB+ RAM (8GB+ recommended for large datasets)

## 🤝 Contributing

Feel free to submit issues, fork the repository, and create pull requests for any improvements.

## 📄 License

This project is open source and available under the MIT License.

## 🙏 Acknowledgments

- ConvNext architecture from Facebook AI Research
- FAISS library from Facebook AI Research
- Streamlit for the web framework
- Oxford Buildings Dataset for testing

## 📧 Contact

For questions or support, please open an issue on the project repository.
# CLIP-Based Image Search Engine

A powerful semantic image search engine using OpenAI's CLIP (Contrastive Language-Image Pre-training) model. Search images using natural language queries!

## Overview

This project implements an intelligent image search system that understands the semantic content of images and text. Unlike traditional keyword-based search, CLIP enables searching images using natural language descriptions like "a dog playing in the park" or "sunset over mountains".

## Features

- 🔍 **Natural Language Search**: Find images using descriptive text queries
- 🎯 **Zero-Shot Learning**: Works without training on your specific dataset
- 🖼️ **Image-to-Image Search**: Find similar images
- ⚡ **Fast Indexing**: Efficient vector similarity search
- 📊 **Similarity Scoring**: Ranked results with confidence scores
- 🎨 **Visual Results**: Interactive visualization of search results
- 💾 **Persistent Index**: Save and load image embeddings

## How It Works

1. **Image Encoding**: CLIP encodes all images in your collection into high-dimensional vectors
2. **Text Encoding**: User queries are encoded into the same vector space
3. **Similarity Search**: Finds images with embeddings closest to the query embedding
4. **Ranking**: Returns top-k most relevant images with similarity scores

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

### 1. Build Image Index

```python
from clip_search import CLIPImageSearch

# Initialize search engine
searcher = CLIPImageSearch()

# Index your image collection
searcher.index_images('path/to/image/folder')

# Save index for later use
searcher.save_index('image_index.pkl')
```

### 2. Search Images

```python
# Load existing index
searcher.load_index('image_index.pkl')

# Search with text
results = searcher.search("a cat sitting on a couch", top_k=5)

# Display results
searcher.display_results(results)
```

### 3. Image-to-Image Search

```python
# Find similar images
similar = searcher.search_by_image('query_image.jpg', top_k=5)
searcher.display_results(similar)
```

## Advanced Usage

### Custom CLIP Models

```python
# Use different CLIP variants
searcher = CLIPImageSearch(model_name='ViT-L/14')  # Larger, more accurate
# Options: 'ViT-B/32', 'ViT-B/16', 'ViT-L/14', 'ViT-L/14@336px'
```

### Batch Processing

```python
# Search multiple queries
queries = [
    "dogs playing",
    "city skyline at night",
    "food on a table"
]
all_results = searcher.batch_search(queries, top_k=3)
```

### Filtering Results

```python
# Search with minimum similarity threshold
results = searcher.search("beach sunset", top_k=10, threshold=0.25)
```

## Project Structure

```
clip-image-search/
├── README.md
├── requirements.txt
├── clip_search.py         # Main search engine
├── indexer.py             # Image indexing utilities
├── visualize.py           # Result visualization
├── demo.py                # Demo script
└── web_app.py             # Gradio web interface
```

## Use Cases

- 📸 **Photo Management**: Organize and search personal photo collections
- 🛒 **E-commerce**: Product discovery using natural descriptions
- 🎨 **Stock Photos**: Find the perfect image for your project
- 📚 **Digital Libraries**: Content-based image retrieval
- 🔬 **Research**: Dataset exploration and analysis

## Performance

- **Indexing Speed**: ~50 images/second (on GPU)
- **Search Speed**: <100ms for 10K image collection
- **Accuracy**: High semantic relevance matching

## Examples

```python
# Example searches
"a red car on a highway"
"person wearing sunglasses"
"mountains covered in snow"
"plate of sushi"
"modern architecture"
```

## Web Interface

Launch an interactive web interface:

```bash
python web_app.py
```

Then open `http://localhost:7860` in your browser!

## Technical Details

**Model**: OpenAI CLIP (ViT-B/32)
- Vision Encoder: Vision Transformer
- Text Encoder: Transformer
- Embedding Dimension: 512
- Training: 400M image-text pairs

**Similarity Metric**: Cosine similarity

## References

- [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020)
- [OpenAI CLIP Blog Post](https://openai.com/blog/clip/)
- [CLIP GitHub Repository](https://github.com/openai/CLIP)

## License

MIT License

## Author

Created as part of a Computer Vision portfolio project.


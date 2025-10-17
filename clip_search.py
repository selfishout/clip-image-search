"""
CLIP-Based Image Search Engine
"""

import torch
import clip
from PIL import Image
import numpy as np
from pathlib import Path
from typing import List, Dict, Union, Tuple
import pickle
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity


class CLIPImageSearch:
    """Semantic image search using CLIP embeddings."""
    
    def __init__(self, model_name='ViT-B/32', device=None):
        """
        Initialize CLIP image search engine.
        
        Args:
            model_name: CLIP model variant
            device: Device to run on (cuda/cpu)
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load CLIP model
        print(f"Loading CLIP model: {model_name}")
        self.model, self.preprocess = clip.load(model_name, device=self.device)
        self.model.eval()
        
        # Storage for indexed images
        self.image_embeddings = None
        self.image_paths = []
        self.indexed = False
        
        print(f"CLIP model loaded on {self.device}")
    
    def encode_images(self, image_paths: List[str]) -> np.ndarray:
        """
        Encode a list of images into CLIP embeddings.
        
        Args:
            image_paths: List of paths to images
            
        Returns:
            numpy array of embeddings (N, D)
        """
        embeddings = []
        
        with torch.no_grad():
            for img_path in tqdm(image_paths, desc="Encoding images"):
                try:
                    image = self.preprocess(Image.open(img_path)).unsqueeze(0).to(self.device)
                    embedding = self.model.encode_image(image)
                    embedding = embedding / embedding.norm(dim=-1, keepdim=True)  # Normalize
                    embeddings.append(embedding.cpu().numpy())
                except Exception as e:
                    print(f"Error processing {img_path}: {e}")
                    continue
        
        return np.vstack(embeddings)
    
    def encode_text(self, text_queries: Union[str, List[str]]) -> np.ndarray:
        """
        Encode text queries into CLIP embeddings.
        
        Args:
            text_queries: Single query or list of queries
            
        Returns:
            numpy array of embeddings
        """
        if isinstance(text_queries, str):
            text_queries = [text_queries]
        
        with torch.no_grad():
            text_tokens = clip.tokenize(text_queries).to(self.device)
            text_embeddings = self.model.encode_text(text_tokens)
            text_embeddings = text_embeddings / text_embeddings.norm(dim=-1, keepdim=True)
        
        return text_embeddings.cpu().numpy()
    
    def index_images(self, image_dir: str, extensions=('.jpg', '.jpeg', '.png', '.bmp', '.webp')):
        """
        Index all images in a directory.
        
        Args:
            image_dir: Path to directory containing images
            extensions: Tuple of valid image extensions
        """
        image_dir = Path(image_dir)
        
        # Find all images
        print(f"Finding images in {image_dir}...")
        self.image_paths = []
        for ext in extensions:
            self.image_paths.extend(list(image_dir.rglob(f"*{ext}")))
        
        self.image_paths = [str(p) for p in self.image_paths]
        print(f"Found {len(self.image_paths)} images")
        
        if len(self.image_paths) == 0:
            print("No images found!")
            return
        
        # Encode all images
        self.image_embeddings = self.encode_images(self.image_paths)
        self.indexed = True
        
        print(f"Indexed {len(self.image_paths)} images")
        print(f"Embedding shape: {self.image_embeddings.shape}")
    
    def search(self, query: str, top_k=5, threshold=0.0) -> List[Dict]:
        """
        Search images using a text query.
        
        Args:
            query: Text description to search for
            top_k: Number of results to return
            threshold: Minimum similarity score (0-1)
            
        Returns:
            List of dictionaries with image paths and similarity scores
        """
        if not self.indexed:
            raise ValueError("No images indexed. Call index_images() first.")
        
        # Encode query
        query_embedding = self.encode_text(query)
        
        # Compute similarities
        similarities = cosine_similarity(query_embedding, self.image_embeddings)[0]
        
        # Get top-k results
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            score = float(similarities[idx])
            if score >= threshold:
                results.append({
                    'path': self.image_paths[idx],
                    'similarity': score,
                    'rank': len(results) + 1
                })
        
        return results
    
    def search_by_image(self, image_path: str, top_k=5, threshold=0.0) -> List[Dict]:
        """
        Find similar images using an image query.
        
        Args:
            image_path: Path to query image
            top_k: Number of results to return
            threshold: Minimum similarity score
            
        Returns:
            List of dictionaries with image paths and similarity scores
        """
        if not self.indexed:
            raise ValueError("No images indexed. Call index_images() first.")
        
        # Encode query image
        query_embedding = self.encode_images([image_path])
        
        # Compute similarities
        similarities = cosine_similarity(query_embedding, self.image_embeddings)[0]
        
        # Get top-k results (excluding the query image itself)
        top_indices = np.argsort(similarities)[::-1]
        
        results = []
        for idx in top_indices:
            # Skip if it's the same image
            if self.image_paths[idx] == image_path:
                continue
            
            score = float(similarities[idx])
            if score >= threshold:
                results.append({
                    'path': self.image_paths[idx],
                    'similarity': score,
                    'rank': len(results) + 1
                })
            
            if len(results) >= top_k:
                break
        
        return results
    
    def batch_search(self, queries: List[str], top_k=5) -> Dict[str, List[Dict]]:
        """
        Search multiple queries at once.
        
        Args:
            queries: List of text queries
            top_k: Number of results per query
            
        Returns:
            Dictionary mapping queries to their results
        """
        results = {}
        for query in queries:
            results[query] = self.search(query, top_k=top_k)
        return results
    
    def display_results(self, results: List[Dict], query_text=None, max_display=5):
        """
        Display search results visually.
        
        Args:
            results: List of result dictionaries
            query_text: Optional query text for title
            max_display: Maximum number of images to display
        """
        if len(results) == 0:
            print("No results to display")
            return
        
        num_display = min(len(results), max_display)
        fig, axes = plt.subplots(1, num_display, figsize=(4 * num_display, 4))
        
        if num_display == 1:
            axes = [axes]
        
        for idx, result in enumerate(results[:num_display]):
            img = Image.open(result['path'])
            axes[idx].imshow(img)
            axes[idx].set_title(f"Rank {result['rank']}\nSimilarity: {result['similarity']:.3f}")
            axes[idx].axis('off')
        
        if query_text:
            fig.suptitle(f'Query: "{query_text}"', fontsize=14, y=1.02)
        
        plt.tight_layout()
        plt.show()
    
    def save_index(self, filepath: str):
        """Save indexed embeddings and paths to disk."""
        if not self.indexed:
            raise ValueError("No images indexed.")
        
        data = {
            'embeddings': self.image_embeddings,
            'paths': self.image_paths
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
        
        print(f"Saved index to {filepath}")
    
    def load_index(self, filepath: str):
        """Load indexed embeddings and paths from disk."""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        self.image_embeddings = data['embeddings']
        self.image_paths = data['paths']
        self.indexed = True
        
        print(f"Loaded index with {len(self.image_paths)} images")
    
    def get_statistics(self) -> Dict:
        """Get statistics about the indexed collection."""
        if not self.indexed:
            return {"error": "No images indexed"}
        
        return {
            'num_images': len(self.image_paths),
            'embedding_dim': self.image_embeddings.shape[1],
            'device': str(self.device),
            'indexed': self.indexed
        }


if __name__ == "__main__":
    # Example usage
    print("CLIP Image Search Engine")
    print("=" * 50)
    
    # Initialize
    searcher = CLIPImageSearch()
    
    # Example: Index images from a folder
    # searcher.index_images('/path/to/images')
    # searcher.save_index('my_index.pkl')
    
    # Example: Search
    # results = searcher.search("a dog playing in the park", top_k=5)
    # searcher.display_results(results, query_text="a dog playing in the park")
    
    print("\nTo use this search engine:")
    print("1. Initialize: searcher = CLIPImageSearch()")
    print("2. Index images: searcher.index_images('path/to/images')")
    print("3. Search: results = searcher.search('your query')")
    print("4. Display: searcher.display_results(results)")


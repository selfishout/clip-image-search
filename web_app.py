"""
Interactive Web Interface for CLIP Image Search
"""

import gradio as gr
from clip_search import CLIPImageSearch
from PIL import Image
import os


class CLIPSearchApp:
    """Gradio web interface for CLIP image search."""
    
    def __init__(self):
        self.searcher = CLIPImageSearch()
        self.indexed = False
    
    def index_directory(self, image_dir):
        """Index images from a directory."""
        if not os.path.exists(image_dir):
            return "Error: Directory does not exist", None
        
        try:
            self.searcher.index_images(image_dir)
            self.indexed = True
            stats = self.searcher.get_statistics()
            return f"Successfully indexed {stats['num_images']} images", None
        except Exception as e:
            return f"Error indexing images: {str(e)}", None
    
    def search_text(self, query, top_k):
        """Search using text query."""
        if not self.indexed:
            return "Please index images first!", []
        
        try:
            results = self.searcher.search(query, top_k=top_k)
            
            if len(results) == 0:
                return "No results found", []
            
            # Prepare image gallery
            images = []
            for result in results:
                images.append((result['path'], f"Similarity: {result['similarity']:.3f}"))
            
            status = f"Found {len(results)} results"
            return status, images
        
        except Exception as e:
            return f"Error: {str(e)}", []
    
    def search_image(self, query_image, top_k):
        """Search using image query."""
        if not self.indexed:
            return "Please index images first!", []
        
        if query_image is None:
            return "Please upload an image", []
        
        try:
            # Save temporary query image
            temp_path = "temp_query.jpg"
            Image.fromarray(query_image).save(temp_path)
            
            results = self.searcher.search_by_image(temp_path, top_k=top_k)
            
            # Clean up
            if os.path.exists(temp_path):
                os.remove(temp_path)
            
            if len(results) == 0:
                return "No results found", []
            
            # Prepare image gallery
            images = []
            for result in results:
                images.append((result['path'], f"Similarity: {result['similarity']:.3f}"))
            
            status = f"Found {len(results)} similar images"
            return status, images
        
        except Exception as e:
            return f"Error: {str(e)}", []
    
    def create_interface(self):
        """Create Gradio interface."""
        
        with gr.Blocks(title="CLIP Image Search Engine") as app:
            gr.Markdown("# 🔍 CLIP Image Search Engine")
            gr.Markdown("Search images using natural language or find similar images!")
            
            # Indexing section
            with gr.Tab("📁 Index Images"):
                gr.Markdown("## Step 1: Index Your Image Collection")
                
                image_dir_input = gr.Textbox(
                    label="Image Directory Path",
                    placeholder="/path/to/your/images",
                    info="Enter the path to the directory containing your images"
                )
                
                index_button = gr.Button("Index Images", variant="primary")
                index_status = gr.Textbox(label="Status", interactive=False)
                
                index_button.click(
                    fn=self.index_directory,
                    inputs=[image_dir_input],
                    outputs=[index_status, gr.Gallery(visible=False)]
                )
            
            # Text search section
            with gr.Tab("🔤 Text Search"):
                gr.Markdown("## Search Images with Natural Language")
                
                text_query = gr.Textbox(
                    label="Search Query",
                    placeholder="e.g., 'a cat sitting on a couch'",
                    info="Describe what you're looking for"
                )
                
                text_top_k = gr.Slider(
                    minimum=1,
                    maximum=20,
                    value=5,
                    step=1,
                    label="Number of Results"
                )
                
                text_search_button = gr.Button("Search", variant="primary")
                text_status = gr.Textbox(label="Status", interactive=False)
                text_gallery = gr.Gallery(label="Results", columns=5, height="auto")
                
                text_search_button.click(
                    fn=self.search_text,
                    inputs=[text_query, text_top_k],
                    outputs=[text_status, text_gallery]
                )
                
                # Example queries
                gr.Markdown("### Example Queries")
                example_queries = [
                    ["a red car on a highway"],
                    ["person wearing sunglasses"],
                    ["mountains covered in snow"],
                    ["plate of food on a table"],
                ]
                gr.Examples(
                    examples=example_queries,
                    inputs=[text_query],
                )
            
            # Image search section
            with gr.Tab("🖼️ Image Search"):
                gr.Markdown("## Find Similar Images")
                
                image_query = gr.Image(
                    label="Upload Query Image",
                    type="numpy"
                )
                
                image_top_k = gr.Slider(
                    minimum=1,
                    maximum=20,
                    value=5,
                    step=1,
                    label="Number of Results"
                )
                
                image_search_button = gr.Button("Find Similar", variant="primary")
                image_status = gr.Textbox(label="Status", interactive=False)
                image_gallery = gr.Gallery(label="Similar Images", columns=5, height="auto")
                
                image_search_button.click(
                    fn=self.search_image,
                    inputs=[image_query, image_top_k],
                    outputs=[image_status, image_gallery]
                )
            
            # Info section
            with gr.Tab("ℹ️ Info"):
                gr.Markdown("""
                ## About CLIP Image Search
                
                This application uses OpenAI's CLIP (Contrastive Language-Image Pre-training) model 
                to enable semantic image search.
                
                ### Features:
                - 🔍 **Natural Language Search**: Find images using descriptive text
                - 🖼️ **Image Similarity**: Find visually similar images
                - ⚡ **Fast**: Efficient vector similarity search
                - 🎯 **Accurate**: State-of-the-art vision-language model
                
                ### How to Use:
                1. **Index**: First, index your image collection in the "Index Images" tab
                2. **Search**: Use text or image queries to find relevant images
                3. **Explore**: Browse results and refine your queries
                
                ### Technical Details:
                - Model: CLIP ViT-B/32
                - Similarity: Cosine similarity
                - Embeddings: 512-dimensional vectors
                
                ### Tips:
                - Be descriptive in your text queries
                - Try different phrasings for better results
                - Use image search to find variations of a specific image
                """)
        
        return app
    
    def launch(self, **kwargs):
        """Launch the Gradio app."""
        app = self.create_interface()
        app.launch(**kwargs)


def main():
    """Launch the web application."""
    app = CLIPSearchApp()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False
    )


if __name__ == "__main__":
    main()


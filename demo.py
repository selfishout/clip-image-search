"""
Demo script for CLIP Image Search
"""

from clip_search import CLIPImageSearch
import os
from pathlib import Path


def demo_basic_search():
    """Basic text search demo."""
    print("=" * 60)
    print("CLIP Image Search - Basic Demo")
    print("=" * 60)
    
    # Initialize search engine
    print("\n1. Initializing CLIP model...")
    searcher = CLIPImageSearch(model_name='ViT-B/32')
    
    # Note: This is a demo. In real usage, you would:
    # searcher.index_images('/path/to/your/images')
    # searcher.save_index('index.pkl')
    
    print("\n2. To use this search engine:")
    print("   • Index your images: searcher.index_images('path/to/images')")
    print("   • Save for later: searcher.save_index('index.pkl')")
    print("   • Load existing index: searcher.load_index('index.pkl')")
    print("   • Search: results = searcher.search('your query', top_k=5)")
    
    print("\n3. Example queries you can try:")
    example_queries = [
        "a dog playing with a ball",
        "sunset over the ocean",
        "person working on laptop",
        "delicious food on a plate",
        "modern architecture building",
        "mountains in winter",
        "flowers in a garden",
        "busy city street",
        "cute cat sleeping",
        "colorful abstract art"
    ]
    
    for i, query in enumerate(example_queries, 1):
        print(f"   {i}. \"{query}\"")


def demo_with_sample_images():
    """Demo with sample online images."""
    print("\n\n" + "=" * 60)
    print("CLIP Search - Sample Images Demo")
    print("=" * 60)
    
    print("\nThis demo shows how to use CLIP for semantic search.")
    print("The search engine can understand queries like:")
    print('  • "animals in nature"')
    print('  • "food photography"')
    print('  • "urban landscape"')
    print('  • "people at work"')
    
    print("\n💡 The model understands:")
    print("  • Objects and their attributes (red car, small dog)")
    print("  • Actions (running, eating, sleeping)")
    print("  • Scenes and contexts (beach, office, park)")
    print("  • Styles and moods (vintage, modern, peaceful)")
    print("  • Relationships (person next to car, cat on chair)")


def demo_advanced_features():
    """Demo advanced features."""
    print("\n\n" + "=" * 60)
    print("Advanced Features Demo")
    print("=" * 60)
    
    print("\n📊 Available Features:")
    
    print("\n1. Text-to-Image Search:")
    print("   results = searcher.search('query', top_k=10)")
    
    print("\n2. Image-to-Image Search:")
    print("   similar = searcher.search_by_image('image.jpg', top_k=5)")
    
    print("\n3. Batch Search:")
    print("   queries = ['cat', 'dog', 'bird']")
    print("   results = searcher.batch_search(queries)")
    
    print("\n4. Filtering with Threshold:")
    print("   results = searcher.search('query', threshold=0.3)")
    
    print("\n5. Visual Display:")
    print("   searcher.display_results(results)")
    
    print("\n6. Save/Load Index:")
    print("   searcher.save_index('index.pkl')")
    print("   searcher.load_index('index.pkl')")
    
    print("\n7. Get Statistics:")
    print("   stats = searcher.get_statistics()")


def demo_use_cases():
    """Show practical use cases."""
    print("\n\n" + "=" * 60)
    print("Real-World Use Cases")
    print("=" * 60)
    
    use_cases = [
        ("📸 Photo Management", "Organize and search personal photo collections"),
        ("🛒 E-commerce Search", "Product discovery with natural language"),
        ("🎨 Stock Photo Search", "Find the perfect image for your project"),
        ("📚 Digital Asset Management", "Content-based retrieval in large libraries"),
        ("🔬 Research", "Dataset exploration and analysis"),
        ("📱 Mobile Apps", "Smart photo gallery search"),
        ("🏢 Enterprise Search", "Document and image management"),
        ("🎓 Education", "Visual learning materials discovery"),
    ]
    
    for title, description in use_cases:
        print(f"\n{title}")
        print(f"  {description}")


def demo_tips():
    """Provide tips for best results."""
    print("\n\n" + "=" * 60)
    print("Tips for Best Results")
    print("=" * 60)
    
    tips = [
        "Be specific: 'golden retriever puppy' vs 'dog'",
        "Describe composition: 'portrait of a person' vs 'person'",
        "Include context: 'car parked on street' vs 'car'",
        "Use adjectives: 'bright sunset' vs 'sunset'",
        "Specify actions: 'person running' vs 'person'",
        "Mention style: 'minimalist design' vs 'design'",
        "Include colors: 'red sports car' vs 'sports car'",
        "Describe mood: 'peaceful landscape' vs 'landscape'",
    ]
    
    print("\n✨ Query Writing Tips:")
    for i, tip in enumerate(tips, 1):
        print(f"  {i}. {tip}")
    
    print("\n⚡ Performance Tips:")
    print("  • Use GPU for faster encoding (automatically detected)")
    print("  • Save index to avoid re-encoding images")
    print("  • Use batch search for multiple queries")
    print("  • Adjust top_k based on your needs")


def main():
    """Run all demos."""
    demo_basic_search()
    demo_with_sample_images()
    demo_advanced_features()
    demo_use_cases()
    demo_tips()
    
    print("\n\n" + "=" * 60)
    print("Demo Complete!")
    print("=" * 60)
    
    print("\n🚀 Ready to start? Here's a quick template:")
    print("""
    from clip_search import CLIPImageSearch
    
    # Initialize
    searcher = CLIPImageSearch()
    
    # Index your images
    searcher.index_images('path/to/your/images')
    searcher.save_index('my_index.pkl')
    
    # Search
    results = searcher.search('your query here', top_k=5)
    
    # Display results
    searcher.display_results(results)
    """)
    
    print("\n🌐 Want a web interface?")
    print("  Run: python web_app.py")
    print("  Then open: http://localhost:7860")
    
    print("\n📖 Read the README.md for more detailed documentation!")


if __name__ == "__main__":
    main()


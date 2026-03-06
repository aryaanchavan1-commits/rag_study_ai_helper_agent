"""
RAG AI Agent - Command Line Interface
A simple CLI interface for the RAG engine
"""

from rag_engine import GroqLegalRAG
from voice_engine import VoiceAdvocate
import os


def main():
    """Main CLI entry point"""
    # Get API key from user
    api_key = os.environ.get('GROQ_API_KEY')
    
    if not api_key:
        api_key = input("Enter your Groq API Key: ").strip()
        if not api_key:
            print("API key is required. Exiting.")
            return
    
    # Default PDF file
    pdf_file = "data/Constitution of India.pdf"
    
    # Check if file exists
    if not os.path.exists(pdf_file):
        print(f"Error: File not found: {pdf_file}")
        return
    
    print("Initializing RAG Agent...")
    
    # Initialize RAG engine
    agent = GroqLegalRAG(pdf_file)
    
    # Initialize voice engine (optional)
    try:
        voice = VoiceAdvocate()
        voice.speak("The Constitution Agent is Active. How may I assist your research today?")
    except Exception as e:
        print(f"Voice engine not available: {e}")
        voice = None
    
    print("\n" + "="*50)
    print("RAG AI Agent - Ready!")
    print("="*50)
    print("Type 'exit' or 'quit' to end the session\n")
    
    # Main conversation loop
    while True:
        try:
            query = input("\nYour Query: ").strip()
            
            if query.lower() in ['exit', 'quit', 'bye']:
                if voice:
                    voice.speak("Thank you for using the RAG AI Agent. Goodbye!")
                print("Thank you for using RAG AI Agent. Goodbye!")
                break
            
            if not query:
                continue
            
            # Get answer
            print("\nSearching...")
            answer = agent.ask(query)
            
            print(f"\nAnswer: {answer}")
            
            # Speak answer if voice is available
            if voice:
                voice.speak(answer)
                
        except KeyboardInterrupt:
            print("\n\nInterrupted. Goodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")


if __name__ == "__main__":
    main()

# RAG AI Agent 🤖

A powerful data-based RAG (Retrieval-Augmented Generation) agent with Streamlit frontend, supporting PDF/images/data files, BERT embeddings, humanized responses, sentiment analysis, and SQLite3 authentication.

## Features

- 📄 **Multi-format File Support**: Upload PDFs, images (PNG, JPG), text files, CSV, and JSON
- 🔍 **BERT Embeddings**: Advanced semantic search using sentence-transformers
- 🎭 **Humanized Responses**: Toggle between direct and conversational responses
- 😊 **Sentiment Analysis**: Automatic sentiment detection on messages
- 💾 **Chat History**: Save and resume previous conversations
- 🔐 **Authentication**: Secure login/signup with SQLite3
- 🔑 **API Key Management**: Enter Groq API key in the web interface

## Installation

1. Clone the repository:
'''bash
git clone https://github.com/aryaanchavan1-commits/rag_study_ai_helper_agent.git
```bash
cd rag_study_ai_helper_agent
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Get a free Groq API key:
   - Visit [Groq Console](https://console.groq.com)
   - Create an account and get your free API key

## Usage

### Streamlit Web Interface (Recommended)

Run the Streamlit app:
```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

### Command Line Interface

```bash
python agent.py
```

## How to Use

1. **Login/Sign Up**: Create an account or login
2. **Enter API Key**: Enter your Groq API key in the sidebar
3. **Upload Files**: Drag and drop PDFs, images, or data files
4. **Process Files**: Click "Process Files" to create embeddings
5. **Ask Questions**: Chat with your documents!
6. **Toggle Humanize Mode**: Switch between direct and humanized responses

## Project Structure

```
rag_ai_agent/
├── app.py                 # Main Streamlit application
├── agent.py               # CLI interface
├── database.py            # SQLite3 database operations
├── rag_engine.py          # RAG engine with BERT embeddings
├── nlp_processor.py       # NLP & sentiment analysis
├── file_handler.py        # File utilities
├── voice_engine.py        # Text-to-speech
├── requirements.txt       # Dependencies
└── data/                  # Sample data directory
    └── Constitution of India.pdf
```

## Database Schema

- **users**: User accounts with hashed passwords
- **sessions**: Chat sessions per user
- **messages**: Chat messages with sentiment
- **files**: Uploaded file records
- **api_keys**: Stored API keys per user

## Technology Stack

- **Frontend**: Streamlit
- **Database**: SQLite3
- **RAG**: LangChain + ChromaDB
- **Embeddings**: sentence-transformers (BERT)
- **LLM**: Groq (Llama 3.1)
- **NLP**: TextBlob, NLTK

## Requirements

- Python 3.13+
- Groq API Key (free)
- 4GB+ RAM recommended for embeddings

## License

MIT License

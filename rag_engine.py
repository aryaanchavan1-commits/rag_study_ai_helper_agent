"""
RAG Engine with BERT embeddings for the RAG AI Agent
Uses groq client directly and sentence-transformers for embeddings
No langchain dependencies
"""

import os
import re
from typing import List, Dict, Any, Optional
import numpy as np

# PDF processing
from pypdf import PdfReader

# Groq client
from groq import Groq

# Sentence transformers for embeddings
from sentence_transformers import SentenceTransformer


class TextSplitter:
    """Simple text splitter for chunking documents"""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def split_text(self, text: str) -> List[str]:
        """Split text into chunks"""
        if not text:
            return []
        
        # Split by paragraphs first
        paragraphs = re.split(r'\n\n+', text)
        
        chunks = []
        current_chunk = ""
        
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            
            # If single paragraph is too long, split by sentences
            if len(current_chunk) + len(para) > self.chunk_size:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                
                # Handle long paragraphs
                if len(para) > self.chunk_size:
                    sentences = re.split(r'(?<=[.!?])\s+', para)
                    current_chunk = ""
                    for sent in sentences:
                        if len(current_chunk) + len(sent) > self.chunk_size:
                            if current_chunk:
                                chunks.append(current_chunk.strip())
                            current_chunk = sent
                        else:
                            current_chunk += " " + sent if current_chunk else sent
                else:
                    current_chunk = para
            else:
                current_chunk += "\n\n" + para if current_chunk else para
        
        # Add remaining chunk
        if current_chunk.strip():
            chunks.append(current_chunk.strip())
        
        return chunks


class RAGEngine:
    """RAG Engine with BERT embeddings for document question-answering"""
    
    def __init__(
        self,
        api_key: str,
        model_name: str = "llama-3.1-8b-instant",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        temperature: float = 0.3
    ):
        """Initialize the RAG engine with BERT embeddings"""
        self.api_key = api_key
        self.model_name = model_name
        self.temperature = temperature
        self.embedding_model_name = embedding_model
        self.documents = []
        self.document_embeddings = np.array([])  # Initialize as empty array
        self.chat_history = []
        
        # Initialize embeddings model
        self._init_embeddings()
        
        # Initialize Groq client
        self._init_groq()
    
    def _init_embeddings(self):
        """Initialize BERT embeddings using sentence-transformers"""
        self.embedding_model = SentenceTransformer(
            'sentence-transformers/all-MiniLM-L6-v2'
        )
    
    def _init_groq(self):
        """Initialize Groq client"""
        self.groq_client = Groq(api_key=self.api_key)
    
    def process_file(self, file_path: str) -> List[str]:
        """Process uploaded file and return text content"""
        file_ext = os.path.splitext(file_path)[1].lower()
        documents = []
        
        try:
            if file_ext == '.pdf':
                # Use pypdf for PDF extraction
                documents = self._process_pdf(file_path)
            elif file_ext == '.txt':
                with open(file_path, 'r', encoding='utf-8') as f:
                    documents.append(f.read())
            elif file_ext == '.csv':
                import pandas as pd
                df = pd.read_csv(file_path)
                documents.append(df.to_string())
            elif file_ext == '.json':
                import json
                with open(file_path, 'r') as f:
                    data = json.load(f)
                    documents.append(str(data))
            elif file_ext in ['.png', '.jpg', '.jpeg', '.gif', '.bmp']:
                # For images, return placeholder (OCR not implemented)
                documents.append(f"[Image file: {os.path.basename(file_path)}]")
            else:
                print(f"Unsupported file type: {file_ext}")
                return []
            
            return documents
            
        except Exception as e:
            print(f"Error processing file {file_path}: {e}")
            return []
    
    def _process_pdf(self, pdf_path: str) -> List[str]:
        """Process PDF using pypdf"""
        documents = []
        try:
            reader = PdfReader(pdf_path)
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    documents.append(text)
        except Exception as e:
            print(f"Error reading PDF: {e}")
        
        return documents
    
    def add_documents(self, documents: List[str]):
        """Add documents to the knowledge base"""
        # Split documents into chunks
        text_splitter = TextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        
        self.documents = []
        for doc in documents:
            chunks = text_splitter.split_text(doc)
            self.documents.extend(chunks)
        
        # Create embeddings
        if self.documents and len(self.documents) > 0:
            print(f"Creating embeddings for {len(self.documents)} chunks...")
            self.document_embeddings = self.embedding_model.encode(
                self.documents,
                show_progress_bar=True
            )
            print("Embeddings created successfully!")
        else:
            # Initialize empty array with correct shape
            self.document_embeddings = np.array([])
    
    def similarity_search(self, query: str, top_k: int = 4) -> List[Dict[str, Any]]:
        """Find most similar documents to query"""
        # Check if embeddings exist and are valid
        if self.document_embeddings is None:
            return []
        
        if len(self.document_embeddings) == 0:
            return []
        
        try:
            # Create query embedding
            query_embedding = self.embedding_model.encode([query])[0]
            
            # Calculate similarities
            similarities = np.dot(self.document_embeddings, query_embedding)
            
            # Get top k indices
            top_indices = np.argsort(similarities)[-top_k:][::-1]
            
            results = []
            for idx in top_indices:
                # Handle both 1D and 2D arrays
                sim_score = similarities[idx]
                if isinstance(sim_score, np.ndarray):
                    sim_score = sim_score.item()
                
                if sim_score > 0:  # Only positive similarities
                    results.append({
                        'content': self.documents[idx],
                        'score': float(sim_score),
                        'index': int(idx)
                    })
            
            return results
        except Exception as e:
            print(f"Error in similarity search: {e}")
            return []
    
    def ask(
        self,
        question: str,
        humanize: bool = False,
        teacher: bool = False
    ) -> Dict[str, Any]:
        """Ask a question and get answer"""
        if not self.documents or len(self.documents) == 0:
            return {
                'answer': 'No documents have been uploaded yet. Please upload some documents first.',
                'sources': []
            }
        
        try:
            # Get relevant documents
            relevant_docs = self.similarity_search(question, top_k=4)
            
            if not relevant_docs:
                return {
                    'answer': 'I could not find relevant information in the uploaded documents. Try uploading more content or rephrasing your question.',
                    'sources': []
                }
            
            # Build context from retrieved documents
            context = "\n\n".join([doc['content'] for doc in relevant_docs])
            
            # Generate answer based on mode
            if teacher:
                answer = self._generate_teacher_answer(question, context, relevant_docs)
            elif humanize:
                answer = self._generate_humanized_answer(question, context, relevant_docs)
            else:
                answer = self._generate_direct_answer(question, context, relevant_docs)
            
            return {
                'answer': answer,
                'sources': relevant_docs
            }
            
        except Exception as e:
            return {
                'answer': f"An error occurred while processing your question: {str(e)}",
                'sources': []
            }
    
    def _generate_direct_answer(self, question: str, context: str, docs: List[Dict]) -> str:
        """Generate direct answer from context"""
        prompt = f"""Based on the provided context, answer the user's question accurately and concisely. 
If the answer is not in the context, say so clearly.

Context:
{context}

Question: {question}

Answer:"""

        try:
            response = self.groq_client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "You are a helpful AI assistant."},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.temperature,
                max_tokens=1024
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"Error generating answer: {str(e)}"
    
    def _generate_humanized_answer(self, question: str, context: str, docs: List[Dict]) -> str:
        """Generate humanized, conversational answer"""
        prompt = f"""You are a friendly, knowledgeable assistant having a conversation with a user. 
Your goal is to help them understand the content in a natural, conversational way.

Guidelines:
- Use a warm, friendly tone like you're explaining to a friend
- Break down complex information into easy-to-understand pieces
- Use examples and analogies when helpful
- Don't just list facts - connect them meaningfully
- If something is unclear, acknowledge it and explain differently
- Add relevant insights beyond just what's in the text
- Make the user feel comfortable asking follow-up questions

Based on this content:

{context}

{question}

Please respond in a friendly, conversational way that helps me understand this better."""

        try:
            response = self.groq_client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "You are a friendly, conversational AI assistant."},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.temperature,
                max_tokens=1024
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"Error generating answer: {str(e)}"
    
    def _generate_teacher_answer(self, question: str, context: str, docs: List[Dict]) -> str:
        """Generate teacher-style explanation"""
        prompt = f"""You are an expert teacher with years of experience explaining complex concepts to students of all levels. 

Context from your study materials:
{context}

The student is asking: {question}

Please teach this concept like a great teacher would. Start with the fundamentals, use an example or two, and make sure the student truly understands the topic."""

        try:
            response = self.groq_client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "You are an expert teacher who explains concepts clearly with examples."},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.temperature,
                max_tokens=1500
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"Error generating answer: {str(e)}"
    
    def get_conversation_history(self) -> List[Dict[str, str]]:
        """Get conversation history"""
        return self.chat_history
    
    def clear_history(self):
        """Clear conversation history"""
        self.chat_history = []


class GroqLegalRAG(RAGEngine):
    """Legacy class for backward compatibility - extends RAGEngine"""
    pass

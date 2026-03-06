"""
RAG AI Agent - Streamlit Application
A data-based RAG agent with authentication, document processing, and humanized responses
"""

import streamlit as st
import os
import tempfile
import shutil
from datetime import datetime
from typing import List, Dict, Any, Optional

# Import our custom modules
from database import db
from rag_engine import RAGEngine
from nlp_processor import nlp_processor, humanized_generator
from voice_engine import VoiceAdvocate

# Page configuration
st.set_page_config(
    page_title="RAG AI Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for styling
st.markdown("""
<style>
    /* Main theme colors */
    :root {
        --primary-color: #1E3A5F;
        --secondary-color: #4A90A4;
        --accent-color: #F5A623;
        --background-color: #0D1B2A;
        --text-color: #E8E8E8;
        --card-color: #1B2838;
    }
    
    /* Force dark theme */
    .stApp {
        background-color: var(--background-color);
        color: var(--text-color);
    }
    
    /* Custom styling */
    .auth-container {
        max-width: 400px;
        margin: 50px auto;
        padding: 30px;
        background-color: var(--card-color);
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
    }
    
    .chat-message {
        padding: 15px;
        border-radius: 10px;
        margin: 10px 0;
    }
    
    .user-message {
        background-color: var(--primary-color);
        margin-left: 20px;
    }
    
    .bot-message {
        background-color: var(--card-color);
        margin-right: 20px;
    }
    
    .humanize-toggle {
        background-color: var(--secondary-color);
        padding: 10px;
        border-radius: 5px;
        margin: 10px 0;
    }
    
    /* File upload styling */
    .stFileUploader {
        background-color: var(--card-color);
        padding: 20px;
        border-radius: 10px;
    }
    
    /* Sidebar styling */
    .sidebar-content {
        background-color: var(--card-color);
    }
    
    /* Button styling */
    .stButton > button {
        background-color: var(--primary-color);
        color: white;
        border-radius: 5px;
        border: none;
    }
    
    .stButton > button:hover {
        background-color: var(--secondary-color);
    }
    
    /* Sentiment badge */
    .sentiment-badge {
        display: inline-block;
        padding: 3px 8px;
        border-radius: 3px;
        font-size: 12px;
        margin-left: 10px;
    }
    
    .sentiment-positive {
        background-color: #28a745;
    }
    
    .sentiment-negative {
        background-color: #dc3545;
    }
    
    .sentiment-neutral {
        background-color: #6c757d;
    }
</style>
""", unsafe_allow_html=True)


# ==================== SESSION STATE MANAGEMENT ====================

def init_session_state():
    """Initialize session state variables"""
    if 'user_id' not in st.session_state:
        st.session_state.user_id = None
    if 'username' not in st.session_state:
        st.session_state.username = None
    if 'authenticated' not in st.session_state:
        st.session_state.authenticated = False
    if 'current_session_id' not in st.session_state:
        st.session_state.current_session_id = None
    if 'rag_engine' not in st.session_state:
        st.session_state.rag_engine = None
    if 'humanize_mode' not in st.session_state:
        st.session_state.humanize_mode = True
    if 'messages' not in st.session_state:
        st.session_state.messages = []
    if 'voice_enabled' not in st.session_state:
        st.session_state.voice_enabled = False
    if 'voice_engine' not in st.session_state:
        st.session_state.voice_engine = None
    if 'teacher_mode' not in st.session_state:
        st.session_state.teacher_mode = False


# ==================== AUTHENTICATION FUNCTIONS ====================

def show_login_form():
    """Display login/signup form"""
    st.markdown('<div class="auth-container">', unsafe_allow_html=True)
    
    st.title("🤖 RAG AI Agent")
    st.markdown("### Welcome! Please login or sign up")
    
    # Toggle between login and signup
    auth_mode = st.radio("Select Mode", ["Login", "Signup"], horizontal=True)
    
    username = st.text_input("Username")
    password = st.text_input("Password", type="password")
    
    if auth_mode == "Login":
        if st.button("Login", use_container_width=True):
            if username and password:
                user = db.verify_user(username, password)
                if user:
                    st.session_state.user_id = user['id']
                    st.session_state.username = user['username']
                    st.session_state.authenticated = True
                    
                    # Check for existing API key
                    api_key = db.get_user_api_key(user['id'])
                    if api_key:
                        st.session_state.api_key = api_key
                    
                    st.rerun()
                else:
                    st.error("Invalid username or password")
            else:
                st.warning("Please enter username and password")
    else:
        if st.button("Sign Up", use_container_width=True):
            if username and password:
                if len(password) < 6:
                    st.error("Password must be at least 6 characters")
                else:
                    user_id = db.create_user(username, password)
                    if user_id:
                        st.success("Account created! Please login.")
                    else:
                        st.error("Username already exists")
            else:
                st.warning("Please enter username and password")
    
    st.markdown('</div>', unsafe_allow_html=True)


def logout():
    """Logout user and clear session state"""
    st.session_state.user_id = None
    st.session_state.username = None
    st.session_state.authenticated = False
    st.session_state.current_session_id = None
    st.session_state.rag_engine = None
    st.session_state.messages = []
    st.rerun()


# ==================== SIDEBAR FUNCTIONS ====================

def show_sidebar():
    """Display sidebar with file upload and settings"""
    with st.sidebar:
        st.title("📎 Upload Files")
        
        # API Key input
        st.markdown("### 🔑 API Key")
        api_key = st.text_input(
            "Enter Groq API Key",
            type="password",
            key="api_key_input",
            help="Get your free API key from https://console.groq.com"
        )
        
        if api_key:
            st.session_state.api_key = api_key
            # Save API key to database
            db.update_user_api_key(st.session_state.user_id, api_key)
            st.success("API Key saved!")
        
        # Check if API key exists in session
        if not st.session_state.get('api_key'):
            st.warning("⚠️ Please enter your Groq API key to use the agent")
        
        # File uploader
        st.markdown("### 📁 Upload Documents")
        uploaded_files = st.file_uploader(
            "Choose files (PDF, Images, TXT, CSV, JSON)",
            type=['pdf', 'png', 'jpg', 'jpeg', 'txt', 'csv', 'json'],
            accept_multiple_files=True,
            key="file_uploader"
        )
        
        if uploaded_files:
            if st.button("Process Files", type="primary"):
                process_uploaded_files(uploaded_files)
        
        # Humanize mode toggle
        st.markdown("### 🎭 Response Mode")
        humanize = st.toggle(
            "Humanized Responses",
            value=st.session_state.humanize_mode,
            help="When enabled, responses will be more conversational and friendly"
        )
        st.session_state.humanize_mode = humanize
        
        # Teacher mode toggle
        teacher = st.toggle(
            "👨‍🏫 Teacher Mode",
            value=st.session_state.teacher_mode,
            help="When enabled, explains concepts like a teacher with examples"
        )
        st.session_state.teacher_mode = teacher
        
        # Voice toggle
        st.markdown("### 🔊 Voice Settings")
        voice_enabled = st.toggle(
            "Enable Voice Output",
            value=st.session_state.voice_enabled,
            help="Speak answers aloud"
        )
        st.session_state.voice_enabled = voice_enabled
        
        # Initialize voice engine if enabled
        if voice_enabled and not st.session_state.voice_engine:
            try:
                st.session_state.voice_engine = VoiceAdvocate()
            except Exception as e:
                st.warning(f"Voice not available: {e}")
        
        # History section
        st.markdown("### 📜 Chat History")
        show_history_section()
        
        # Logout button
        st.markdown("---")
        if st.button("🚪 Logout", use_container_width=True):
            logout()


def show_history_section():
    """Show chat history in sidebar"""
    sessions = db.get_user_sessions(st.session_state.user_id)
    
    if not sessions:
        st.info("No chat history yet")
        return
    
    for session in sessions:
        col1, col2 = st.columns([3, 1])
        with col1:
            if st.button(
                f"📝 {session['title'][:20]}...",
                key=f"session_{session['id']}"
            ):
                load_session(session['id'])
        with col2:
            if st.button("🗑️", key=f"delete_{session['id']}"):
                delete_session(session['id'])


def process_uploaded_files(uploaded_files: List[Any]):
    """Process uploaded files and create vector store"""
    if not st.session_state.get('api_key'):
        st.error("Please enter your API key first!")
        return
    
    with st.spinner("Processing files..."):
        # Create temporary directory for files
        temp_dir = tempfile.mkdtemp()
        
        try:
            # Save uploaded files
            saved_files = []
            for uploaded_file in uploaded_files:
                file_path = os.path.join(temp_dir, uploaded_file.name)
                with open(file_path, 'wb') as f:
                    f.write(uploaded_file.getbuffer())
                saved_files.append(file_path)
            
            # Initialize RAG engine
            rag = RAGEngine(
                api_key=st.session_state.api_key,
                model_name="llama-3.1-8b-instant"
            )
            
            # Process all files
            all_documents = []
            for file_path in saved_files:
                docs = rag.process_file(file_path)
                all_documents.extend(docs)
            
            if not all_documents:
                st.error("No content could be extracted from the files")
                return
            
            # Add documents to create embeddings
            rag.add_documents(all_documents)
            
            # Debug: Print document count
            print(f"Processed {len(all_documents)} document pages")
            print(f"Created {len(rag.documents)} text chunks")
            print(f"Embeddings shape: {rag.document_embeddings.shape if len(rag.document_embeddings) > 0 else 'empty'}")
            
            # Store in session state
            st.session_state.rag_engine = rag
            
            # Create new session if not exists
            if not st.session_state.current_session_id:
                session_title = f"Chat - {datetime.now().strftime('%Y-%m-%d %H:%M')}"
                session_id = db.create_session(
                    st.session_state.user_id,
                    session_title
                )
                st.session_state.current_session_id = session_id
            
            # Save files to database
            for file_path in saved_files:
                file_ext = os.path.splitext(file_path)[1].lower()
                db.add_file(
                    st.session_state.user_id,
                    st.session_state.current_session_id,
                    os.path.basename(file_path),
                    file_path,
                    file_ext
                )
            
            st.success(f"✅ Processed {len(uploaded_files)} files successfully!")
            
        except Exception as e:
            st.error(f"Error processing files: {str(e)}")
        
        finally:
            # Cleanup temp directory
            shutil.rmtree(temp_dir, ignore_errors=True)


def load_session(session_id: int):
    """Load a previous chat session"""
    session = db.get_session(session_id)
    if not session:
        return
    
    st.session_state.current_session_id = session_id
    
    # Load messages
    messages = db.get_session_messages(session_id)
    st.session_state.messages = messages
    
    # Load humanize mode
    st.session_state.humanize_mode = bool(session.get('humanize_mode', True))
    
    st.rerun()


def delete_session(session_id: int):
    """Delete a chat session"""
    db.delete_session(session_id)
    if st.session_state.current_session_id == session_id:
        st.session_state.current_session_id = None
        st.session_state.messages = []
    st.rerun()


# ==================== CHAT INTERFACE ====================

def show_chat_interface():
    """Display the main chat interface"""
    st.title("🤖 RAG AI Agent")
    
    # Show current mode indicator
    if st.session_state.teacher_mode:
        mode_emoji = "👨‍🏫"
        mode_text = "Teacher"
    elif st.session_state.humanize_mode:
        mode_emoji = "🎭"
        mode_text = "Humanized"
    else:
        mode_emoji = "📋"
        mode_text = "Direct"
    
    st.markdown(f"**{mode_emoji} Mode:** {mode_text} responses")
    
    # Display chat messages
    for message in st.session_state.messages:
        display_message(message)
    
    # Chat input
    if prompt := st.chat_input("Ask a question about your documents..."):
        handle_user_message(prompt)


def display_message(message: Dict[str, Any]):
    """Display a single chat message"""
    role = message.get('role', 'user')
    content = message.get('content', '')
    sentiment = message.get('sentiment')
    
    with st.chat_message(role):
        st.markdown(content)
        
        # Show sentiment badge if available
        if sentiment:
            sentiment_class = f"sentiment-{sentiment}"
            st.markdown(
                f'<span class="sentiment-badge {sentiment_class}">{sentiment}</span>',
                unsafe_allow_html=True
            )


def handle_user_message(prompt: str):
    """Handle user message and generate response"""
    # Analyze sentiment
    sentiment = nlp_processor.analyze_sentiment(prompt)
    sentiment_label = sentiment['sentiment']
    
    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)
        st.markdown(
            f'<span class="sentiment-badge sentiment-{sentiment_label}">{sentiment_label}</span>',
            unsafe_allow_html=True
        )
    
    # Save user message to database
    if st.session_state.current_session_id:
        db.add_message(
            st.session_state.current_session_id,
            "user",
            prompt,
            sentiment_label
        )
    
    # Add to session state
    st.session_state.messages.append({
        "role": "user",
        "content": prompt,
        "sentiment": sentiment_label
    })
    
    # Generate response
    if not st.session_state.get('rag_engine'):
        response_content = "Please upload and process documents first before asking questions."
        
        with st.chat_message("assistant"):
            st.markdown(response_content)
        
        st.session_state.messages.append({
            "role": "assistant",
            "content": response_content,
            "sentiment": None
        })
        
        if st.session_state.current_session_id:
            db.add_message(
                st.session_state.current_session_id,
                "assistant",
                response_content,
                None
            )
        return
    
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                # Get response from RAG engine
                result = st.session_state.rag_engine.ask(
                    prompt,
                    humanize=st.session_state.humanize_mode,
                    teacher=st.session_state.teacher_mode
                )
                
                answer = result.get('answer', 'I could not find an answer to your question.')
                
                # Apply humanization if enabled
                if st.session_state.humanize_mode:
                    answer = humanized_generator.generate_response(
                        answer,
                        prompt,
                        sentiment
                    )
                
                st.markdown(answer)
                
                # Speak answer if voice is enabled
                if st.session_state.voice_enabled and st.session_state.voice_engine:
                    try:
                        st.session_state.voice_engine.speak(answer)
                    except Exception as e:
                        st.warning(f"Voice error: {e}")
                
                # Show sources if available
                if result.get('sources'):
                    with st.expander("📚 View Sources"):
                        for i, source in enumerate(result['sources'], 1):
                            st.markdown(f"**Source {i}:**")
                            st.markdown(f"_{source['content']}..._")
                
                # Analyze response sentiment
                response_sentiment = nlp_processor.analyze_sentiment(answer)
                
                # Save to database
                if st.session_state.current_session_id:
                    db.add_message(
                        st.session_state.current_session_id,
                        "assistant",
                        answer,
                        response_sentiment['sentiment']
                    )
                
                # Add to session state
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sentiment": response_sentiment['sentiment']
                })
                
            except Exception as e:
                error_msg = f"An error occurred: {str(e)}"
                st.error(error_msg)
                
                # Save error message
                if st.session_state.current_session_id:
                    db.add_message(
                        st.session_state.current_session_id,
                        "assistant",
                        error_msg,
                        "negative"
                    )
                
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_msg,
                    "sentiment": "negative"
                })


# ==================== MAIN APPLICATION ====================

def main():
    """Main application entry point"""
    try:
        # Initialize session state
        init_session_state()
        
        # Check authentication
        if not st.session_state.authenticated:
            show_login_form()
        else:
            # Show sidebar
            show_sidebar()
            
            # Show main chat interface
            show_chat_interface()
    except Exception as e:
        st.error(f"An error occurred: {str(e)}")
        import traceback
        st.code(traceback.format_exc())


if __name__ == "__main__":
    main()

"""
NLP Processor with sentiment analysis and text processing
"""

from typing import Dict, Any, List, Optional
import re
from textblob import TextBlob
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet', quiet=True)

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab', quiet=True)


class NLPProcessor:
    """NLP processor for sentiment analysis and text processing"""
    
    def __init__(self):
        """Initialize NLP processor"""
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
    
    def analyze_sentiment(self, text: str) -> Dict[str, Any]:
        """
        Analyze sentiment of text
        
        Returns:
            Dict with sentiment polarity, subjectivity, and label
        """
        if not text or not text.strip():
            return {
                'polarity': 0.0,
                'subjectivity': 0.0,
                'sentiment': 'neutral',
                'confidence': 0.0
            }
        
        blob = TextBlob(text)
        polarity = blob.sentiment.polarity
        subjectivity = blob.sentiment.subjectivity
        
        # Determine sentiment label
        if polarity > 0.1:
            sentiment = 'positive'
        elif polarity < -0.1:
            sentiment = 'negative'
        else:
            sentiment = 'neutral'
        
        # Calculate confidence based on absolute polarity
        confidence = abs(polarity)
        
        return {
            'polarity': round(polarity, 3),
            'subjectivity': round(subjectivity, 3),
            'sentiment': sentiment,
            'confidence': round(confidence, 3)
        }
    
    def analyze_message_sentiment(self, message: str, is_user: bool = True) -> str:
        """
        Analyze and return sentiment label for a message
        
        Args:
            message: The text to analyze
            is_user: Whether the message is from user (for context)
            
        Returns:
            Sentiment label: 'positive', 'negative', or 'neutral'
        """
        result = self.analyze_sentiment(message)
        return result['sentiment']
    
    def get_emotional_indicators(self, text: str) -> Dict[str, int]:
        """
        Get emotional indicators from text
        
        Returns:
            Dictionary of emotional indicators and their counts
        """
        text_lower = text.lower()
        
        indicators = {
            'question_marks': text.count('?'),
            'exclamation_marks': text.count('!'),
            'capital_words': len(re.findall(r'\b[A-Z]{2,}\b', text)),
            'happy_emojis': len(re.findall(r'[:;]-?\)', text)),
            'sad_emojis': len(re.findall(r'[:;]-?\(', text)),
            'love_words': len(re.findall(r'\b(love|amazing|awesome|fantastic|great|wonderful|excellent)\b', text_lower)),
            'frustration_words': len(re.findall(r'\b(frustrated|annoyed|angry|upset|confused|wrong|error|problem|issue)\b', text_lower)),
            'uncertainty_words': len(re.findall(r'\b(maybe|perhaps|possibly|think|believe|guess|not sure)\b', text_lower))
        }
        
        return indicators
    
    def preprocess_text(self, text: str) -> str:
        """
        Preprocess text for NLP tasks
        
        Returns:
            Preprocessed text
        """
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text)
        
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^\w\s.,!?]', '', text)
        
        # Normalize whitespace
        text = ' '.join(text.split())
        
        return text
    
    def extract_keywords(self, text: str, top_n: int = 10) -> List[str]:
        """
        Extract keywords from text
        
        Args:
            text: Input text
            top_n: Number of top keywords to return
            
        Returns:
            List of keywords
        """
        # Tokenize
        tokens = word_tokenize(text.lower())
        
        # Remove stopwords and non-alphabetic tokens
        tokens = [token for token in tokens 
                  if token.isalpha() and token not in self.stop_words]
        
        # Lemmatize
        tokens = [self.lemmatizer.lemmatize(token) for token in tokens]
        
        # Count frequency
        from collections import Counter
        word_freq = Counter(tokens)
        
        # Get top N
        keywords = [word for word, count in word_freq.most_common(top_n)]
        
        return keywords
    
    def get_text_summary(self, text: str) -> Dict[str, Any]:
        """
        Get a summary of text statistics
        
        Returns:
            Dictionary with text statistics
        """
        # Tokenize sentences and words
        sentences = sent_tokenize(text)
        words = word_tokenize(text)
        
        # Filter to only alphabetic words
        words = [w for w in words if w.isalpha()]
        
        return {
            'char_count': len(text),
            'word_count': len(words),
            'sentence_count': len(sentences),
            'avg_word_length': sum(len(w) for w in words) / len(words) if words else 0,
            'avg_sentence_length': len(words) / len(sentences) if sentences else 0
        }
    
    def detect_intent(self, text: str) -> Dict[str, Any]:
        """
        Detect user intent from text
        
        Returns:
            Dictionary with detected intents and confidence
        """
        text_lower = text.lower()
        
        intents = {
            'greeting': {
                'patterns': ['hello', 'hi', 'hey', 'good morning', 'good evening', 'howdy'],
                'weight': 0
            },
            'question': {
                'patterns': ['what', 'how', 'why', 'when', 'where', 'who', 'which', '?'],
                'weight': 0
            },
            'request': {
                'patterns': ['please', 'can you', 'could you', 'would you', 'need to', 'want to'],
                'weight': 0
            },
            'thanks': {
                'patterns': ['thank', 'thanks', 'appreciate', 'grateful'],
                'weight': 0
            },
            'goodbye': {
                'patterns': ['bye', 'goodbye', 'see you', 'later', 'exit', 'quit'],
                'weight': 0
            }
        }
        
        # Calculate weights
        for intent, data in intents.items():
            for pattern in data['patterns']:
                if pattern in text_lower:
                    data['weight'] += 1
        
        # Get top intent
        top_intent = max(intents.items(), key=lambda x: x[1]['weight'])
        
        return {
            'primary_intent': top_intent[0] if top_intent[1]['weight'] > 0 else 'statement',
            'confidence': min(top_intent[1]['weight'] / 2, 1.0),
            'all_intents': {k: v['weight'] for k, v in intents.items()}
        }


class HumanizedResponseGenerator:
    """Generate humanized, conversational responses"""
    
    def __init__(self, nlp_processor: NLPProcessor):
        """Initialize with NLP processor"""
        self.nlp = nlp_processor
    
    def generate_response(
        self,
        base_answer: str,
        user_question: str,
        sentiment: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Generate a humanized response based on answer and context
        
        Args:
            base_answer: The raw answer from RAG
            user_question: The user's question
            sentiment: Optional sentiment analysis result
            
        Returns:
            Humanized response string
        """
        # Analyze question sentiment
        if sentiment is None:
            sentiment = self.nlp.analyze_sentiment(user_question)
        
        # Get emotional indicators
        emotions = self.nlp.get_emotional_indicators(user_question)
        
        # Build humanized response
        response_parts = []
        
        # Add conversational opener based on sentiment
        if sentiment['sentiment'] == 'positive':
            response_parts.append("I'm glad you're asking about this!")
        elif sentiment['sentiment'] == 'negative':
            response_parts.append("I understand this might be concerning, let me help you with that.")
        
        # Add the main answer in a conversational way
        if emotions['uncertainty_words'] > 0:
            response_parts.append(f"Based on what I found, here's what I can tell you:")
        else:
            response_parts.append(f"Here's what I found for you:")
        
        # Add the answer
        response_parts.append(base_answer)
        
        # Add follow-up suggestion
        response_parts.append(self._generate_follow_up(user_question))
        
        return '\n\n'.join(response_parts)
    
    def _generate_follow_up(self, question: str) -> str:
        """Generate a follow-up suggestion"""
        keywords = self.nlp.extract_keywords(question, top_n=3)
        
        if keywords:
            return f"Would you like me to explain more about {' or '.join(keywords[:2])}?"
        else:
            return "Feel free to ask more questions if you'd like to dive deeper into any aspect!"
    
    def make_conversational(self, text: str) -> str:
        """Make text more conversational"""
        # Add transitions
        transitions = [
            "You know, ",
            "Actually, ",
            "Here's the thing - ",
            "Let me explain: ",
            "Here's what I mean: "
        ]
        
        # Check if text needs conversational elements
        if len(text) > 100 and not text.startswith("I'm") and not text.startswith("I"):
            import random
            return random.choice(transitions) + text
        
        return text


# Global NLP processor instance
nlp_processor = NLPProcessor()
humanized_generator = HumanizedResponseGenerator(nlp_processor)

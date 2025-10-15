import streamlit as st
import torch
from tokenizers import Tokenizer
import sys
import os
from translate import translate, load_model_and_tokenizer
import time

# Page configuration
st.set_page_config(
    page_title="English to Sanskrit Translator",
    page_icon="🕉️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #2E86AB;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sanskrit-text {
        font-size: 1.5rem;
        color: #A23B72;
        font-weight: bold;
        text-align: center;
        padding: 1rem;
        background-color: #F8F9FA;
        border-radius: 10px;
        border-left: 5px solid #A23B72;
    }
    .english-text {
        font-size: 1.2rem;
        color: #2E86AB;
        padding: 1rem;
        background-color: #F0F8FF;
        border-radius: 10px;
        border-left: 5px solid #2E86AB;
    }
    .stButton button {
        background-color: #2E86AB;
        color: white;
        border: none;
        padding: 0.5rem 2rem;
        border-radius: 5px;
        font-size: 1rem;
    }
    .stButton button:hover {
        background-color: #1B5E7A;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state for model and tokenizer
if 'model' not in st.session_state:
    st.session_state.model = None
if 'tokenizer' not in st.session_state:
    st.session_state.tokenizer = None
if 'loaded' not in st.session_state:
    st.session_state.loaded = False

@st.cache_resource
def initialize_model():
    """Load model and tokenizer with caching"""
    try:
        model, tokenizer = load_model_and_tokenizer()
        return model, tokenizer
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None, None

def main():
    # Header
    st.markdown('<h1 class="main-header">🕉️ English to Sanskrit Translator</h1>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("About")
        st.markdown("""
        This app translates English sentences to Sanskrit using a trained 
        Transformer model.
        
        **Features:**
        - Real-time translation
        - Batch processing
        - Copy to clipboard
        
        **Example sentences:**
        - A boy is reading a book.
        - The sun rises in the east.
        - Knowledge is power.
        - Peace is the ultimate goal.
        """)
        
        st.header("Settings")
        show_confidence = st.checkbox("Show translation confidence", value=False)
        
        st.markdown("---")
        st.markdown("Built with ❤️ using Streamlit & PyTorch")
    
    # Main content area
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📝 Input English Text")
        
        # Text input area
        input_method = st.radio(
            "Input method:",
            ["Single sentence", "Multiple sentences"],
            horizontal=True
        )
        
        if input_method == "Single sentence":
            english_text = st.text_area(
                "Enter English sentence:",
                height=100,
                placeholder="Type your English sentence here...\nExample: A boy is reading a book."
            )
            sentences = [english_text.strip()] if english_text.strip() else []
        else:
            multiple_sentences = st.text_area(
                "Enter multiple sentences (one per line):",
                height=150,
                placeholder="Enter one sentence per line...\nExample:\nA boy is reading a book.\nThe sun is shining brightly.\nKnowledge is power."
            )
            sentences = [s.strip() for s in multiple_sentences.split('\n') if s.strip()]
        
        # Translate button
        translate_clicked = st.button("Translate to Sanskrit 🚀", use_container_width=True)
    
    with col2:
        st.subheader("🕉️ Sanskrit Translation")
        
        # Model loading status
        if not st.session_state.loaded:
            with st.spinner("Loading translation model... This may take a moment."):
                st.session_state.model, st.session_state.tokenizer = initialize_model()
                if st.session_state.model and st.session_state.tokenizer:
                    st.session_state.loaded = True
                    st.success("Model loaded successfully!")
                else:
                    st.error("Failed to load model. Please check if model files exist.")
                    return
        
        # Display translations
        if translate_clicked and sentences:
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            for i, sentence in enumerate(sentences):
                if not sentence:
                    continue
                    
                status_text.text(f"Translating: {sentence[:50]}...")
                progress_bar.progress((i) / len(sentences))
                
                try:
                    # Perform translation
                    start_time = time.time()
                    sanskrit_translation = translate(
                        st.session_state.model, 
                        sentence, 
                        st.session_state.tokenizer
                    )
                    translation_time = time.time() - start_time
                    
                    # Display results
                    st.markdown(f'<div class="english-text">English: {sentence}</div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="sanskrit-text">Sanskrit: {sanskrit_translation}</div>', unsafe_allow_html=True)
                    
                    # Additional info
                    with st.expander("Translation Details"):
                        col_a, col_b = st.columns(2)
                        with col_a:
                            st.metric("Translation Time", f"{translation_time:.2f}s")
                        with col_b:
                            st.metric("Input Length", len(sentence))
                    
                    # Copy to clipboard button
                    if st.button(f"Copy to Clipboard", key=f"copy_{i}"):
                        st.code(sanskrit_translation, language="text")
                        st.success("Copied to clipboard!")
                    
                    st.markdown("---")
                    
                except Exception as e:
                    st.error(f"Error translating: '{sentence}'. Error: {str(e)}")
            
            progress_bar.progress(100)
            status_text.text("Translation completed!")
            
            # Show summary
            st.success(f"✅ Successfully translated {len([s for s in sentences if s])} sentences!")
        
        elif translate_clicked and not sentences:
            st.warning("Please enter some text to translate.")
        
        else:
            # Placeholder for translation results
            st.info("Enter English text and click 'Translate to Sanskrit' to see results here.")
            
            # Example translations
            with st.expander("See example translations"):
                examples = {
                    "A boy is reading a book.": "एकः बालकः पुस्तकं पठति।",
                    "The sun rises in the east.": "सूर्यः पूर्वदिशि उदेति।",
                    "Knowledge is power.": "ज्ञानं शक्तिः अस्ति।"
                }
                
                for eng, sans in examples.items():
                    st.markdown(f"**English:** {eng}")
                    st.markdown(f"**Sanskrit:** `{sans}`")
                    st.markdown("---")

if __name__ == "__main__":
    main()
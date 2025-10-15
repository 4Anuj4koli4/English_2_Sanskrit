import torch
from tokenizers import Tokenizer
import sys
import os

# Import our custom model architecture
from model import Seq2SeqTransformer

# =============================================================================
# 1. CONFIGURATION
# =============================================================================
# --- Paths ---
TOKENIZER_PATH = 'english_sanskrit_bpe_tokenizer.json'
MODEL_PATH = 'models/best_model.pth' 

# --- Device ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# --- Model Hyperparameters ---
NUM_ENCODER_LAYERS = 2
NUM_DECODER_LAYERS = 2
D_MODEL = 256
NHEAD = 4
DIM_FEEDFORWARD = 1024

# =============================================================================
# 2. MODEL LOADING FUNCTION
# =============================================================================
def load_model_and_tokenizer():
    """Load the model and tokenizer for translation"""
    # Load tokenizer
    if not os.path.exists(TOKENIZER_PATH):
        raise FileNotFoundError(f"Tokenizer file not found: {TOKENIZER_PATH}")
    
    tokenizer = Tokenizer.from_file(TOKENIZER_PATH)
    SRC_VOCAB_SIZE = tokenizer.get_vocab_size()
    TGT_VOCAB_SIZE = tokenizer.get_vocab_size()

    # Initialize Model
    model = Seq2SeqTransformer(NUM_ENCODER_LAYERS, NUM_DECODER_LAYERS, D_MODEL, NHEAD,
                               SRC_VOCAB_SIZE, TGT_VOCAB_SIZE, DIM_FEEDFORWARD).to(device)
    
    # Load trained weights
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    
    print(f"Loading model weights from {MODEL_PATH}")
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    
    return model, tokenizer

# =============================================================================
# 3. TRANSLATION FUNCTION
# =============================================================================
def translate(model, sentence, tokenizer):
    """Translate a single sentence from English to Sanskrit"""
    model.eval()
    sos_idx = tokenizer.token_to_id("[SOS]")
    eos_idx = tokenizer.token_to_id("[EOS]")
    pad_idx = tokenizer.token_to_id("[PAD]")

    # Preprocess and tokenize input
    src_tokens = [sos_idx] + tokenizer.encode(sentence.lower()).ids + [eos_idx]
    src_tensor = torch.LongTensor(src_tokens).unsqueeze(0).to(device)
    src_pad_mask = (src_tensor == pad_idx).to(device)

    # Encode source sentence
    with torch.no_grad():
        memory = model.encoder(src_tensor, src_pad_mask)

    # Generate translation autoregressively
    tgt_tokens = [sos_idx]
    
    for i in range(100):  # Max length
        tgt_tensor = torch.LongTensor(tgt_tokens).unsqueeze(0).to(device)
        tgt_len = tgt_tensor.shape[1]
        
        # Create lookahead mask for decoder
        tgt_lookahead_mask = torch.triu(
            torch.ones((tgt_len, tgt_len), device=device) == 1
        ).transpose(0, 1)
        tgt_lookahead_mask = tgt_lookahead_mask.float().masked_fill(
            tgt_lookahead_mask == 0, float('-inf')
        ).masked_fill(tgt_lookahead_mask == 1, float(0.0))
        
        # Decode next token
        with torch.no_grad():
            output = model.decoder(tgt_tensor, memory, tgt_lookahead_mask, src_pad_mask)
            pred_token = model.generator(output[:, -1]).argmax(dim=-1).item()

        tgt_tokens.append(pred_token)

        # Stop if EOS token is generated
        if pred_token == eos_idx:
            break

    # Decode tokens to string
    decoded_tokens = tgt_tokens[1:-1]  # Remove SOS and EOS
    return tokenizer.decode(decoded_tokens)

# =============================================================================
# 4. MAIN EXECUTION BLOCK (for standalone use)
# =============================================================================
if __name__ == "__main__":
    try:
        model, tokenizer = load_model_and_tokenizer()
        
        if len(sys.argv) > 1:
            source_sentence = sys.argv[1]
        else:
            source_sentence = "A boy is reading a book."

        print("\n" + "="*50)
        print(f"English Source:  '{source_sentence}'")
        
        translation = translate(model, source_sentence, tokenizer)
        
        print(f"Sanskrit Target: '{translation}'")
        print("="*50)
        
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)
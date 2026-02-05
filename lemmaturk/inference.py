import torch
import json
import os
from .model import Seq2SeqTransformer

# Model Hyperparameters (Must match training configuration)
EMBED_DIM = 256
NHEAD = 8
FFN_HID_DIM = 512
NUM_ENCODER_LAYERS = 3
NUM_DECODER_LAYERS = 3
DROPOUT = 0.1

class Lemmatizer:
    def __init__(self, device=None):
        """
        Initializes the Lemmatizer by loading the model architecture and weights.
        """
        # Determine device (CUDA if available, else CPU)
        if device:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            
        # Locate resources relative to this file
        base_path = os.path.dirname(os.path.abspath(__file__))
        weights_path = os.path.join(base_path, "weights", "best_transformer.pth")
        vocab_path = os.path.join(base_path, "weights", "vocab.json")

        # Load Vocabulary
        if not os.path.exists(vocab_path):
            raise FileNotFoundError(f"Vocabulary file not found at {vocab_path}")
            
        with open(vocab_path, "r", encoding="utf-8") as f:
            self.char_to_idx = json.load(f)
        
        self.idx_to_char = {v: k for k, v in self.char_to_idx.items()}
        self.vocab_size = len(self.char_to_idx)
        
        # Define Special Tokens
        self.SOS_TOKEN = "<SOS>"
        self.EOS_TOKEN = "<EOS>"
        self.UNK_TOKEN = "<UNK>"

        # Initialize Model Architecture
        self.model = Seq2SeqTransformer(
            NUM_ENCODER_LAYERS, NUM_DECODER_LAYERS, EMBED_DIM, NHEAD,
            self.vocab_size, self.vocab_size, FFN_HID_DIM, DROPOUT
        ).to(self.device)

        # Load Pre-trained Weights
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"Model weights not found at {weights_path}")

        # map_location ensures it works on CPU even if trained on GPU
        state_dict = torch.load(weights_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state_dict)
        self.model.eval()

    def _generate_square_subsequent_mask(self, sz):
        """Generates a mask to prevent the model from seeing future tokens."""
        mask = (torch.triu(torch.ones((sz, sz), device=self.device)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask

    def lemmatize(self, word):
        """
        Finds the lemma (root) of a single Turkish word.
        
        Args:
            word (str): The input word to analyze.
            
        Returns:
            str: The lemma of the word.
        """
        self.model.eval()
        
        # Preprocessing
        src_tokens = [self.char_to_idx.get(c, self.char_to_idx[self.UNK_TOKEN]) for c in word] + [self.char_to_idx[self.EOS_TOKEN]]
        src_tensor = torch.LongTensor(src_tokens).unsqueeze(0).to(self.device)
        src_mask = torch.zeros((src_tensor.shape[1], src_tensor.shape[1]), device=self.device).type(torch.bool)

        # Encode
        with torch.no_grad():
            memory = self.model.encode(src_tensor, src_mask)

        # Decode (Greedy Search)
        ys = torch.ones(1, 1).fill_(self.char_to_idx[self.SOS_TOKEN]).type(torch.long).to(self.device)
        
        max_len = len(word) + 5 # Lemma is usually shorter or slightly longer than the word
        for i in range(max_len):
            tgt_mask = self._generate_square_subsequent_mask(ys.size(1))
            with torch.no_grad():
                out = self.model.decode(ys, memory, tgt_mask)
                prob = self.model.generator(out[:, -1])
            
            _, next_word = torch.max(prob, dim=1)
            next_word = next_word.item()

            if next_word == self.char_to_idx[self.EOS_TOKEN]:
                break
            
            # Append prediction to input for next step
            ys = torch.cat([ys, torch.ones(1, 1).type_as(src_tensor.data).fill_(next_word)], dim=1)

        # Post-processing
        res_tokens = [self.idx_to_char[t.item()] for t in ys[0]]
        return "".join(res_tokens[1:])

import fm
import numpy as np
import torch
from torch import nn
from .RNALanguageModel import RNALanguageModel

class FakeIdentityLayer(nn.Identity):
    def __init__(self):
        super().__init__()
        
    def forward(self, input, 
                self_attn_padding_mask=None, 
                need_head_weights=None):
        return input, None

class RNAFMEmbeddings(RNALanguageModel):
    def __init__(self):
        super().__init__()
        self._model, self._alphabet = fm.pretrained.rna_fm_t12()
        self._model = self._model.to(self._device)
        self._model = self._model.eval()
        self.tokenizer = {
           '<cls>': 0, '<pad>': 1, '<eos>': 2, '<unk>': 3, 
           'A': 4, 'C': 5, 'G': 6, 'U': 7, 
           'R': 8, 'Y': 9, 'K': 10, 'M': 11, 
           'S': 12, 'W': 13, 'B': 14, 'D': 15, 
           'H': 16, 'V': 17, 'N': 18, '-': 19, 
           '<null_1>': 20, '<null_2>': 21, '<null_3>': 22, '<null_4>': 23, 
           '<mask>': 24
        }
        self.detokenizer = {v: k for k, v in self.tokenizer.items()}

    @property
    def model_params(self):
        return {
            "max_length": 1024,
            "dim": 640,
            "layer": 12
        }

    @property
    def model(self):
        return self._model

    def short_circuit(self, layers: list[int] = []):
        # check out of bound
        if any(layer >= self.model_params["layer"] for layer in layers):
            raise ValueError(f"Layer indices must be less than {self.model_params['layer']}.")
        if len(layers) > 0:
            for l in layers:
                self._model.layers[l] = FakeIdentityLayer()  # set to identity to short circuit
            
    def encode(self, sequence: str, layer: list[int] = [12]):
        seq_tuple = [("tmp", sequence)]
        batch_converter = self._alphabet.get_batch_converter()
        _, _, batch_tokens = batch_converter(seq_tuple)
        batch_tokens = batch_tokens.to(self._device)
        with torch.no_grad():
            results = self._model(batch_tokens, repr_layers=layer)
        token_embeddings = np.array(
            [results["representations"][i].detach().cpu().numpy()[0, 1:-1, :] for i in layer]
        )
        return token_embeddings
    
    def decode(self, embedding: np.ndarray):
        """
        Decode the embedding to logits.
        Args:
            embedding (np.ndarray): The embedding to decode.
        Returns:
            np.ndarray: The decoded logits.
        """
        embedding_on_device = torch.from_numpy(embedding).to(self._device)
        with torch.no_grad():
            out = self._model.lm_head(embedding_on_device)[0, :, :].cpu().numpy()
        return out

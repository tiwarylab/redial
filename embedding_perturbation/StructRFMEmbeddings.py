from transformers import BertForMaskedLM

from .RNALanguageModel import RNALanguageModel
from structRFM.infer import structRFM_infer

import numpy as np
import torch
import torch.nn as nn

from pathlib import Path
from os import PathLike

class FakeIdentityLayer(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, hidden_states, *args, **kwargs):
        output_attentions = kwargs.get("output_attentions", False)
        # In BERT, the return is usually (hidden_states, attentions, cross_attentions)
        # Standard tuple indexing works: layer_outputs[0] is hidden_states.
        if output_attentions:
            return (hidden_states, None, None) 
        return (hidden_states,)

class StructRFMEmbeddings(RNALanguageModel):
    def __init__(self, 
                 pretrained_path: PathLike = Path("/home/dteng/rna_db/structRFM_checkpoint"),
                 ) -> None:   

        super().__init__()
        self._model_params = {
            "max_length": 514,
            "dim": 768,
            "layer": 12,
            "num_attention_heads": 12,
            "device": self._device,
        }
        self._model: structRFM_infer = structRFM_infer(from_pretrained=pretrained_path, **self._model_params)
        self.tokenizer = {
            "<BOS>": 0,
            "<EOS>": 1,
            "<PAD>": 2,
            "<MASK>": 3,
            "<SS>": 4,
            "A": 5,
            "U": 6,
            "C": 7,
            "G": 8,
        }
        self.detokenizer = {v: k for k, v in self.tokenizer.items()}

    @property
    def model_params(self):
        return self._model_params
    
    @property
    def model(self) -> BertForMaskedLM:
        # note there is an additional layer of wrapping
        return self._model.model
    
    def short_circuit(self, layers: list[int] = []):
        # check if out of bound
        if any(layer >= self._model_params["layer"] for layer in layers):
            raise ValueError(f"Layer indices must be less than {self._model_params['layer']}.")     

        # set to identity   
        import torch.nn as nn
        if len(layers) > 0:
            for l in layers:
                self.model.bert.encoder.layer[l] = FakeIdentityLayer()
    
    def encode(self, sequence: str, layer: list[int] = [12]) :
        # 12 * L * 768
        all_layers = self._model.extract_raw_feature(sequence, return_all=True)[1:]
        my_layers = np.array([all_layers[i-1].detach().cpu().numpy()[1:-1, :] for i in layer])
        return my_layers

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
            out = self.model.cls(embedding_on_device)[0, :, :]
        out = out.cpu().numpy()
        return out
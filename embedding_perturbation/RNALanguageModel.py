'''
This is the abstract class of RNALanguageModel class. It defines all necessary interface.
'''

from abc import ABC, abstractmethod
import torch
import numpy as np

class RNALanguageModel:
    def __init__(self):
        if torch.cuda.is_available():
            self._device = torch.device("cuda")
        else:
            self._device = torch.device("cpu")
        self._model = None
        self.tokenizer = {}
        self.detokenizer = {}

    @abstractmethod
    def encode(self, sequence, layer=None) -> np.ndarray:
        """
        Compute the embedding for a given RNA sequence.
        Args:
            sequence (str): The RNA sequence (e.g., "ACGU").
            layer (int or list of int, optional): If the model has multiple layers, specify which layer(s) to return.
                If None, return the final layer. If an int, return that specific layer. If a list of int, return those layers.
        Returns:
            np.ndarray or list of np.ndarray: The embedding(s) for the input sequence.
        """        
        raise NotImplementedError("Subclasses must implement this method.")
    
    @property
    def model_params(self) -> dict:
        """
        This should return a dictionary containing at least three entries: "max_length", "dim", and "layer".
        "max_length" (int): The maximum length of the input sequence that the model can handle.
        "dim" (int): The dimensionality of the output embeddings.
        "layer" (int): The number of layers in the model.
        This information is crucial for downstream tasks to understand the capabilities and limitations of the model.
        """
        return {
            "max_length": None,
            "dim": None,
            "layer": None
        }
    
    @property
    def model(self):
        """
        Return the raw model object.
        """
        return self._model

    @abstractmethod
    def short_circuit(self, layers: list[int] = []) -> None:
        """
        Short circuit specific layers of the model. 
        This is useful for analyzing the contribution of specific layers to the final embedding.
        Args:
            layers (list[int]): A list of layer indices to short circuit. If empty, do nothing.
        """
        raise NotImplementedError("Subclasses must implement this method.")
    
    def decode(self, embedding) -> np.ndarray:
        """
        Decode the embedding to logits.
        Args:
            embedding (np.ndarray): The embedding to decode.
        Returns:
            np.ndarray: The decoded logits.
        """
        raise NotImplementedError("Subclasses must implement this method.")

    def perplexity(self, sequence: str, logits: np.ndarray) -> float:
        """
        Compute the perplexity between the predicted logits and the target.
        Args:
            sequence (str): The input sequence.
            logits (np.ndarray): The predicted logits.
        Returns:
            float: The computed perplexity value.
        """        


        seq_len = len(sequence)
        logits_len = logits.shape[0]
        if seq_len != logits_len:
            raise ValueError(f"Sequence length {seq_len} does not match logits length {logits_len}.")
        
        token_ids = np.array([self.tokenizer[nt] for nt in sequence])
    
        # numeric stability trick
        shift_logits = logits - np.max(logits, axis=-1, keepdims=True)
        log_probs = shift_logits - np.log(np.sum(np.exp(shift_logits), axis=-1, keepdims=True))
        
        # take sequence tokens as target and compute perplexity
        target_log_probs = log_probs[np.arange(seq_len), token_ids]
        avg_reconstruction_loss = -np.mean(target_log_probs)

        return float(np.exp(avg_reconstruction_loss))
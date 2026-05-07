import numpy as np
from .RNAFMEmbeddings import RNAFMEmbeddings
from .StructRFMEmbeddings import StructRFMEmbeddings
from .RNALanguageModel import RNALanguageModel

class ContactPredictor:
    def __init__(self, model: RNALanguageModel):
        """
        Initialize once. If your models require loading weights (e.g., PyTorch),
        do it here to avoid reloading them for every sequence.
        """
        self._model = model

    def _layer_norm(self, embedding, delta=1e-8):
        mean = embedding.mean(axis=0, keepdims=True)
        std = embedding.std(axis=0, keepdims=True)
        return (embedding - mean) / (std + delta)

    def _mutate(self, seq, index):
        nucleotides = ['A', 'C', 'G', 'U']
        original = seq[index]
        return [seq[:index] + n + seq[index+1:] for n in nucleotides if n != original]

    def _apc(self, contact):
        row_mean = contact.mean(axis=1, keepdims=True)
        col_mean = contact.mean(axis=0, keepdims=True)
        total_mean = contact.mean()
        # Handle division by zero if total_mean is 0
        return contact - (row_mean * col_mean) / (total_mean + 1e-8)

    def predict(self, sequence, layer=12, do_apc=True):
        """The main logic for a single sequence."""
        L = len(sequence)
        contact = np.zeros((L, L))
        
        # Pre-calculate original embedding
        orig_emb = self._layer_norm(self._model.encode(sequence, layer=[layer])[0])
        
        for i in range(L):
            mutated_seqs = self._mutate(sequence, i)
            for m_seq in mutated_seqs:
                m_emb = self._layer_norm(self._model.encode(m_seq, layer=[layer])[0])
                delta = np.linalg.norm(orig_emb - m_emb, axis=-1)
                contact[i, :] += delta

        if do_apc:
            contact = self._apc(contact)
        
        # Symmetrize
        contact = 0.5 * (contact + contact.T)

        # normalize to [0, 1]
        contact = contact - contact.min()
        if contact.max() > 0:
            contact = contact / contact.max()

        return contact

# --- High-level API for other scripts ---
def batch_predict(sequences, model):
    """
    This is what your database script would call.
    """
    predictor = ContactPredictor(model=model)
    results = {}
    for i, seq in enumerate(sequences):
        print(f"Processing sequence {i+1}/{len(sequences)}...")
        results[seq] = predictor.predict(seq)
    return results


if __name__ == "__main__":

    import json, tqdm, pathlib
    with open("../2_comparison/database.json", "r") as f:
        data = json.load(f)
    
    predictor_rfm = ContactPredictor(model=RNAFMEmbeddings())
    predictor_sfm = ContactPredictor(model=StructRFMEmbeddings())

    # iterator = tqdm.tqdm(data.keys(), total=len(data))
    iterator = tqdm.tqdm(["2LPT", "6UGG", "8ITS"], total=3)  # for debugging
    for k in iterator:
        seq = data[k]["sequence"]
        if len(seq) > 512:
            continue
        
        rnafm_dest = pathlib.Path("rnafm") / f"{k}.npy"
        structrfm_dest = pathlib.Path("structrfm") / f"{k}.npy"
        # if rnafm_dest.exists() and structrfm_dest.exists():
        #    continue

        iterator.set_description(f"{k} [{len(seq)}]")
        np.save(rnafm_dest, predictor_rfm.predict(seq))
        np.save(structrfm_dest, predictor_sfm.predict(seq))

"""Optional tokenizer extension for continued pretraining (a Phase 4 ablation).

Adds Sinhala pieces from our SentencePiece model to the base model's tokenizer. A piece is added
when it is all Sinhala script, at least 2 characters long, and the base tokenizer currently needs
at least `min_parts` tokens for it. Pieces are taken in the SentencePiece model's id order (for
BPE that is merge order, so frequent pieces come first).

New embedding rows start as the mean of the rows of the base tokenizer's tokens for that piece,
so a new token initially means roughly what its parts meant. During training only those new rows
are trained (PEFT `trainable_token_indices`), not the whole embedding matrix.

The pieces are added as Hugging Face "added tokens": they are matched in the raw text before the
base tokenizer runs. Sentencepiece's word-boundary marker is stripped, so a piece also matches
inside a word.
"""

from __future__ import annotations

from sfm.sinhala import is_sinhala_char

SP_SPACE = "\u2581"


def sinhala_pieces(sp_model_file: str) -> list[str]:
    """All-Sinhala pieces (>= 2 characters, word marker removed) of a SentencePiece model, in id order."""
    import sentencepiece as spm

    sp = spm.SentencePieceProcessor(model_file=sp_model_file)
    out, seen = [], set()
    for i in range(sp.get_piece_size()):
        if sp.is_control(i) or sp.is_unknown(i) or sp.is_byte(i):
            continue
        piece = sp.id_to_piece(i).replace(SP_SPACE, "")
        if len(piece) >= 2 and all(is_sinhala_char(c) or c == "\u200d" for c in piece) and piece not in seen:
            seen.add(piece)
            out.append(piece)
    return out


def select_new_tokens(pieces: list[str], tokenizer, n: int, min_parts: int = 2) -> list[str]:
    vocab = tokenizer.get_vocab()
    out = []
    for p in pieces:
        if len(out) >= n:
            break
        if p in vocab:
            continue
        if len(tokenizer.encode(p, add_special_tokens=False)) >= min_parts:
            out.append(p)
    return out


def extend(tokenizer, model, new_tokens: list[str]) -> list[int]:
    """Add tokens, resize the model and initialise the new rows. Returns the new token ids."""
    import torch

    parts = [tokenizer.encode(t, add_special_tokens=False) for t in new_tokens]
    tokenizer.add_tokens(new_tokens)
    new_ids = tokenizer.convert_tokens_to_ids(new_tokens)
    model.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    emb_in = model.get_input_embeddings().weight
    emb_out = model.get_output_embeddings()
    tied = emb_out is None or emb_out.weight.data_ptr() == emb_in.data_ptr()
    with torch.no_grad():
        for tid, ids in zip(new_ids, parts, strict=True):
            emb_in[tid] = emb_in[ids].float().mean(0).to(emb_in.dtype)
            if not tied:
                emb_out.weight[tid] = emb_out.weight[ids].float().mean(0).to(emb_out.weight.dtype)
    return list(new_ids)

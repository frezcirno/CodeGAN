"""
Download and preprocess CodeSearchNet Java (via CodeXGLUE `google/code_x_glue_ct_code_to_text`)
into `(train_dataset, valid_dataset, test_dataset)` TensorDatasets compatible with
`train/gen_train.py`, `train/dis_train.py`, `train/gan_train.py`, and `train/scst_train.py`.
"""
import argparse
import os
import re
import string
import sys
from typing import List, Tuple

import numpy as np
import torch
from datasets import load_dataset
from torch.utils.data import TensorDataset

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import tokenizer
from preprocess import token_utils

BAD_WORDS = ['todo :', 'xxx :', '/ *', '{ @', '<! --', '---', '///', '***', '~~~', 'http : //', 'https : //']
XML_REGEXP = re.compile(r"<\w+ |< \/ \w+ >")
NUM_REGEXP = re.compile(r"^[+-]?\d+(\.\d+)?[fFdDlL]?$")


def clean_code_tokens(code_tokens: List[str]) -> str:
    out: List[str] = []
    for tok in code_tokens:
        if NUM_REGEXP.match(tok):
            out.append("<NUM>")
            continue
        if len(tok) >= 2 and ((tok[0] == '"' and tok[-1] == '"') or (tok[0] == "'" and tok[-1] == "'")):
            stripped = tok.strip(""" .-_+*=":;!?$#/\\<>()[]{}'""")
            out.extend(token_utils.tokenize_docstring_from_string(stripped))
            continue
        for seg in token_utils.split_snake_case(tok):
            if token_utils.need_camel_split(seg):
                out.extend(token_utils.split_camel_case(seg))
            else:
                out.append(seg)
    return " ".join(out)


def truncate_docstring(tokens: List[str]) -> List[str]:
    res = []
    for t in tokens:
        if t == "@param":
            break
        res.append(t)
        if t == ".":
            break
    return res


def encode_split(split_ds, src_max_len: int, tgt_max_len: int, split_name: str) -> TensorDataset:
    codes: List[str] = []
    docs: List[str] = []
    total = len(split_ds)

    for ex in split_ds:
        doc_toks = truncate_docstring(ex["docstring_tokens"])
        if not (4 < len(doc_toks) <= 32):
            continue
        doc_str = " ".join(doc_toks)
        if not doc_str.isascii() or not any(c in string.ascii_letters for c in doc_str):
            continue
        doc_lower = doc_str.lower()
        if any(bw in doc_lower for bw in BAD_WORDS) or XML_REGEXP.search(doc_str) or doc_str.endswith("{"):
            continue

        code_str = clean_code_tokens(ex["code_tokens"])
        code_word_cnt = code_str.count(" ") + 1 if code_str else 0
        if not (3 < code_word_cnt <= 950) or not code_str.isascii():
            continue

        codes.append(code_str.lower())
        docs.append(doc_lower)

    print(f"[{split_name}] kept {len(codes)} / {total} samples after cleaning")

    # Fast Rust batch BPE encoding
    code_encs = tokenizer.tokenizer.encode_batch(codes)
    doc_encs = tokenizer.tokenizer.encode_batch(docs)

    bos = tokenizer.bos_token_id
    eos = tokenizer.eos_token_id
    pad = tokenizer.pad_token_id

    n = len(codes)
    code_ids = np.full((n, src_max_len), pad, dtype=np.int64)
    code_mask = np.zeros((n, src_max_len), dtype=np.int64)
    doc_ids = np.full((n, tgt_max_len), pad, dtype=np.int64)
    doc_mask = np.zeros((n, tgt_max_len), dtype=np.int64)

    for i, (ce, de) in enumerate(zip(code_encs, doc_encs)):
        c_seq = [bos] + ce.ids[: src_max_len - 2] + [eos]
        code_ids[i, : len(c_seq)] = c_seq
        code_mask[i, : len(c_seq)] = 1

        d_seq = [bos] + de.ids[: tgt_max_len - 2] + [eos]
        doc_ids[i, : len(d_seq)] = d_seq
        doc_mask[i, : len(d_seq)] = 1

    return TensorDataset(
        torch.from_numpy(code_ids),
        torch.from_numpy(code_mask),
        torch.from_numpy(doc_ids),
        torch.from_numpy(doc_mask),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", "--output", type=str, default="data/csn_java.bin")
    parser.add_argument("--src_max_len", type=int, default=256)
    parser.add_argument("--tgt_max_len", type=int, default=32)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    print("Loading google/code_x_glue_ct_code_to_text (java) from HuggingFace...")
    ds = load_dataset("google/code_x_glue_ct_code_to_text", "java")

    train_td = encode_split(ds["train"], args.src_max_len, args.tgt_max_len, "train")
    valid_td = encode_split(ds["validation"], args.src_max_len, args.tgt_max_len, "valid")
    test_td = encode_split(ds["test"], args.src_max_len, args.tgt_max_len, "test")

    torch.save((train_td, valid_td, test_td), args.output)
    print(f"Saved dataset to {args.output} ({os.path.getsize(args.output) / 1024 / 1024:.1f} MB)")


if __name__ == "__main__":
    main()

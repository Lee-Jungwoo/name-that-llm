"""Inference for a trained GPT-family style LM. The model file contains its vocabulary."""
import re
import unicodedata

import numpy as np


TOKEN = re.compile(r"\r?\n(?:[ \t]*\r?\n)*|[^\W\d_]+|\d+|[^\w\s]",re.UNICODE)
RADIX = 1024
AUTHORS = ("gpt-5.6-luna","gpt-5.6-sol","gpt-5.6-terra")


def load_weights(path):
    with np.load(path,allow_pickle=False) as archive:
        if archive["format"].item() != "matched-gpt-style-lm-v1" or list(archive["authors"]) != list(AUTHORS):
            raise ValueError("Unexpected style model format or author order")
        vocab = {text: i + 1 for i, text in enumerate(archive["vocabulary"].astype(str))}
        params = {name: archive[name] for name in archive.files if name.split("_")[0].isdigit()}
        alpha = float(archive["alpha"])
    if len(params) != 48 or len(vocab) >= RADIX - 1 or not np.isfinite(alpha):
        raise ValueError("Incomplete style model")
    return params, vocab, alpha


def sequence(text,vocab):
    out=[]
    for token in TOKEN.findall(unicodedata.normalize("NFKC",text)):
        if "\n" in token:
            feature="PARAGRAPH" if token.count("\n")>1 else "NEWLINE"
        elif token.isdigit():
            feature=f"NUMBER_{min(len(token),5)}"
        elif token.isalpha():
            lower=token.lower()
            if lower in vocab:
                feature=lower
            else:
                shape="lower" if token.islower() else "title" if token.istitle() else "upper" if token.isupper() else "mixed"
                size=next((k for k in (2,4,7,10) if len(token)<=k),20)
                feature=f"WORD_{shape}_{size}"
        else:
            feature=token if token in vocab else "SYMBOL"
        out.append(vocab[feature])
    return np.asarray(out,dtype=np.int64)


def keys(tokens):
    key=tokens.copy()
    yield key
    for distance in (1,2,3):
        prefix=np.zeros(len(key),dtype=np.int64)
        if len(tokens)>distance:
            prefix[distance:]=tokens[:-distance]
        key=prefix*(RADIX**distance)+key
        yield key


def lookup(key,values,counts):
    pos=np.minimum(np.searchsorted(values,key),len(values)-1)
    return np.where(values[pos]==key,counts[pos],0)


def score(text,weights,vocab):
    tokens=sequence(text,vocab)
    if not len(tokens):
        return np.zeros(3)
    levels=list(keys(tokens))
    out=[]
    for i in range(len(AUTHORS)):
        probability=np.full(len(tokens),1/len(vocab))
        for level,k in enumerate(levels):
            prefix=f"{i}_{level}_"
            num=lookup(k,weights[prefix+"keys"],weights[prefix+"counts"])
            den=lookup(k//RADIX,weights[prefix+"contexts"],weights[prefix+"totals"])
            probability=(num+16*probability)/(den+16)
        out.append(np.log(probability).sum()/np.sqrt(len(tokens)))
    out=np.asarray(out)
    return out-out.mean()


def combine(parent, style, linked):
    new=parent.copy()
    agree=(style==linked)
    only_style=(style!=parent)&(linked==parent)
    only_link=(linked!=parent)&(style==parent)
    new[agree|only_style]=style[agree|only_style]
    new[only_link]=linked[only_link]
    # Conflicting corrections retain the original label.
    return new


def style_decisions(texts, scores, tagged, names, reader_weight, model_file):
    if tuple(names[1:]) != AUTHORS or names[0] != "gpt-5.5":
        raise ValueError("Unexpected class order for the style model")
    weights, vocabulary, alpha = load_weights(model_file)
    result = np.asarray(tagged).copy()
    full_winner = np.asarray(names)[scores.argmax(1)]
    trio = np.flatnonzero((result != names[0]) & (result == full_winner))
    if len(trio):
        z = np.stack([score(texts[i], weights, vocabulary) for i in trio])
        result[trio] = np.asarray(names[1:])[(scores[trio, 1:] + reader_weight * alpha * z).argmax(1)]
    return result

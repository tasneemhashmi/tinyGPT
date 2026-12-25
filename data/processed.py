import re

with open("data/raw/frankenstein.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()

preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', raw_text)
preprocessed = [item.strip() for item in preprocessed if item.strip()]

all_words = sorted(set(preprocessed))
#extend the vocabulary in case of unknown words
all_words.extend(["<|endoftext|>", "<|unk|>"])
vocab_size = len(all_words)

#assigning unique ID to all words in the vocab by direct dictionary comprehension
vocab = {token:integer for integer, token in enumerate(all_words)}
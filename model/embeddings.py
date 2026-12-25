import torch
import torch.nn as nn
import tiktoken
from data.processed import raw_text
import training.dataset as dataset

tokenizer = tiktoken.get_encoding("gpt2")

vocab_size = 50257
embedding_dim = 256

#create embedding layer
token_embedding_layer = nn.Embedding(vocab_size, embedding_dim)

#need a data loader
max_length = 4
dataloader = dataset.create_dataloader(
    raw_text, batch_size=8, max_length=max_length,
    stride=max_length, shuffle=False
)
data_iter = iter(dataloader)
inputs, targets = next(data_iter)

#create token embeddings
token_embeddings = token_embedding_layer(inputs)

#create positional embeddings layer
context_length = max_length
pos_embedding_layer = nn.Embedding(context_length, embedding_dim)

#create positional embeddings
pos_embeddings = pos_embedding_layer(torch.arange(max_length))

#input embeddings
input_embeddings = token_embeddings + pos_embeddings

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

max_length = 4
dataloader = dataset.create_dataloader(
    raw_text, batch_size=8, max_length=max_length,
    stride =max_length, shuffle=False
)
data_iter = iter(dataloader)
inputs, targets = next(data_iter)

token_embeddings = token_embedding_layer(inputs)
print(token_embeddings.shape)

#create positional embeddings layer
context_length = max_length
pos_embedding_layer = nn.Embedding(context_length, embedding_dim)

pos_embeddings = pos_embedding_layer(torch.arange(max_length))

#input embeddings
input_embeddings = token_embeddings + pos_embeddings
print(input_embeddings.shape)
print(input_embeddings)
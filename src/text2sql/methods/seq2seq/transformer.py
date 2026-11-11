import math

import torch
import torch.nn as nn

# Use the shared keyword list so the output space matches the LSTM exactly
from text2sql.methods.seq2seq.LSTM_data_prep import NUM_KEYWORDS

# Based on https://docs.pytorch.org/docs/2.14/generated/torch.nn.Transformer.html
# and The Annotated Transformer (sinusoidal positional encoding, padding + look-ahead masks).


def sinusoidal_encoding(max_len, d_model):
    """
    Sine and cosine positional encodings of shape (max_len, d_model):
    even dimensions use sin, odd dimensions use cos, each at a different frequency.
    """
    position = torch.arange(max_len).unsqueeze(1).float()
    dimensions = torch.arange(0, d_model, 2).float()
    angles = position / (10000 ** (dimensions / d_model))

    encoding = torch.zeros(max_len, d_model)
    encoding[:, 0::2] = torch.sin(angles)
    encoding[:, 1::2] = torch.cos(angles)
    return encoding


class TransformerSeq2Seq(nn.Module):
    """
    Transformer encoder-decoder for text-to-SQL with a copy mechanism.

    The encoder reads the question followed by "<col> column name" for every column.
    At each step the decoder either writes one of the NUM_KEYWORDS SQL keywords or copies a
    token from the input (a column-name word or a WHERE value word).

    The output has the same format as the LSTM, so loss, decoding and evaluation can be shared:
    probabilities of shape (batch, target_len, NUM_KEYWORDS + source_len), where index k < NUM_KEYWORDS
    means "write keyword k" and index NUM_KEYWORDS + i means "copy input token i".

    Args:
        vocab_size (int): size of the vocabulary (ignored when glove_matrix is given)
        glove_matrix (torch.Tensor): (vocab_size, 300) GloVe matrix from make_glove_matrix, or None for random
        embedding_dim (int): size of the token embeddings (300 for GloVe)
        d_model (int): hidden size of the transformer
        nhead (int): number of attention heads
        num_layers (int): number of encoder layers and of decoder layers
        dim_feedforward (int): hidden size of each feed-forward block
        dropout (float): dropout rate
        max_len (int): longest sequence the positional encoding supports (longest train input is 189 tokens)
        pad_id (int): id of <pad> in the vocabulary
    """

    def __init__(self, vocab_size=None, glove_matrix=None, embedding_dim=300, d_model=256, nhead=8,
                 num_layers=2, dim_feedforward=1024, dropout=0.1, max_len=256, pad_id=0):
        super().__init__()
        self.d_model = d_model
        self.pad_id = pad_id

        # token embeddings, shared by encoder and decoder (both read words from the same vocab)
        if glove_matrix is not None:
            self.token_embedding = nn.Embedding.from_pretrained(glove_matrix, freeze=False, padding_idx=pad_id)
            embedding_dim = glove_matrix.size(1)
        else:
            self.token_embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)

        # project GloVe's 300 dimensions down to the transformer's width
        self.projection = nn.Linear(embedding_dim, d_model)
        self.register_buffer("positional", sinusoidal_encoding(max_len, d_model), persistent=False)
        self.dropout = nn.Dropout(dropout)

        self.transformer = nn.Transformer(d_model=d_model, nhead=nhead,
                                          num_encoder_layers=num_layers, num_decoder_layers=num_layers,
                                          dim_feedforward=dim_feedforward, dropout=dropout, batch_first=True)

        self.keyword_layer = nn.Linear(d_model, NUM_KEYWORDS)  # score for each keyword
        self.copy_query = nn.Linear(d_model, d_model)          # decoder state -> query over encoder outputs
        self.write_flag_layer = nn.Linear(2 * d_model, 1)      # write a keyword (1) or copy from input (0)

    def embed(self, ids):
        """
        Token ids (batch, len) -> projected embeddings + positional encoding (batch, len, d_model)
        """
        length = ids.size(1)
        if length > self.positional.size(0):
            raise ValueError(f"sequence of {length} tokens is longer than max_len={self.positional.size(0)}")
        x = self.projection(self.token_embedding(ids))
        return self.dropout(x + self.positional[:length])

    def encode(self, input_ids):
        """
        Run encoder once. Returns the encoder outputs and  input padding mask
        """
        source_padding = input_ids.eq(self.pad_id)  # True where the input is padding
        memory = self.transformer.encoder(self.embed(input_ids), src_key_padding_mask=source_padding)
        return memory, source_padding

    def decode(self, memory, source_padding, decoder_inputs):
        """
        Run the decoder over decoder_inputs (teacher forcing, or the tokens generated so far)
        and return probabilities of shape (batch, target_len, NUM_KEYWORDS + source_len)
        """
        target_len = decoder_inputs.size(1)
        # look-ahead mask: position t may only attend to positions <= t (True = blocked)
        look_ahead = torch.triu(torch.ones(target_len, target_len, dtype=torch.bool,
                                           device=decoder_inputs.device), diagonal=1)
        target_padding = decoder_inputs.eq(self.pad_id)

        output = self.transformer.decoder(self.embed(decoder_inputs), memory,
                                          tgt_mask=look_ahead,
                                          tgt_key_padding_mask=target_padding,
                                          memory_key_padding_mask=source_padding)

        # write head: distribution over the SQL keywords
        keyword_probability = torch.softmax(self.keyword_layer(output), dim=-1)

        # copy head: scaled dot-product attention of each decoder state over the encoder outputs
        copy_scores = self.copy_query(output) @ memory.transpose(1, 2) / math.sqrt(self.d_model)
        copy_scores = copy_scores.masked_fill(source_padding.unsqueeze(1), float("-inf"))
        copy_probability = torch.softmax(copy_scores, dim=-1)

        # gate between writing and copying, from the decoder state and what it is attending to
        copy_context = copy_probability @ memory
        write_probability = torch.sigmoid(self.write_flag_layer(torch.cat([output, copy_context], dim=-1)))

        return torch.cat([write_probability * keyword_probability,
                          (1 - write_probability) * copy_probability], dim=-1)

    def forward(self, batch):
        """
        Takes same batch dict as the LSTM (from make_batch) and returns the same probability tensor.
        """
        memory, source_padding = self.encode(batch["input_ids"])
        return self.decode(memory, source_padding, batch["decoder_inputs"])

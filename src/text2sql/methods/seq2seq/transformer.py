import math

import torch
import torch.nn as nn

from text2sql.methods.seq2seq.LSTM_data_prep import KEYWORDS, NUM_KEYWORDS

# https://docs.pytorch.org/docs/2.14/generated/torch.nn.Transformer.html
# and The Annotated Transformer: sinusoidal positional encoding, padding + look-ahead masks, warmup

COPY_MODES = ["pointer", "cross_attention"]


def sinusoidal_encoding(max_len, d_model):
    """
    Sine and cosine positional encodings of shape (max_len, d_model):
    even dimensions sin, odd dimensions cos
    """
    position = torch.arange(max_len).unsqueeze(1).float()
    dimensions = torch.arange(0, d_model, 2).float()
    angles = position / (10000 ** (dimensions / d_model))

    encoding = torch.zeros(max_len, d_model)
    encoding[:, 0::2] = torch.sin(angles)
    encoding[:, 1::2] = torch.cos(angles)
    return encoding


def warmup_schedule(optimizer, warmup_steps):
    """
    learning rate warmup, the same shape as The Annotated Transformer's:
    the rate rises linearly for warmup_steps, reaching the optimizer's lr (the peak), then decays with 1/sqrt(step).

    Unlike the paper's version, the peak is the optimizer's lr instead of d_model^-0.5 * warmup^-0.5, so a short
    warmup (for a small training subset) doesn't push the peak rate up, and models of different widths
    train at the same rate.

    call scheduler.step() after every optimizer.step()
    """
    def multiplier(step):
        step = max(step, 1)  # LambdaLR starts at step 0
        return min(step / warmup_steps, (warmup_steps / step) ** 0.5)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


class CopyAttentionDecoderLayer(nn.TransformerDecoderLayer):


    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # no dropout on these weights, theyre a probability distribution over input positions
        self.multihead_attn.dropout = 0.0
        self.cross_attention = None

    def _mha_block(self, x, mem, attn_mask, key_padding_mask, is_causal=False):
        x, self.cross_attention = self.multihead_attn(x, mem, mem,
                                                      attn_mask=attn_mask,
                                                      key_padding_mask=key_padding_mask,
                                                      is_causal=is_causal,
                                                      need_weights=True, average_attn_weights=True)
        return self.dropout2(x)


class TransformerSeq2Seq(nn.Module):
    """
    Transformer encoder-decoder for text-to-SQL with copy mechanism.

    The encoder reads the question followed by "<col> column name" for every column.
    decoder either writes one of the NUM_KEYWORDS SQL keywords or copies a
    token from the input (a column name or a WHERE value word)
    Args:
        vocab_size (int): size of the vocabulary (ignored when glove_matrix is given)
        glove_matrix (torch.Tensor): (vocab_size, 300) glove matrix from make_glove_matrix, or none for random
        embedding_dim (int): size of the token embeddings (300 for GloVe)
        d_model (int): hidden size of the transformer
        nhead (int): num of attention heads (must divide d_model)
        num_layers (int): num of encoder layers and decoder layers
        dim_feedforward (int): hidden size of each feed forward block
        dropout (float): dropout
        max_len (int): longest sequence supported
        pad_id (int): id of <pad> in the vocabulary
        freeze_embeddings (bool): keep glove vectors fixed during training
        use_projection (bool): project embeddings to d_model with a linear layer
        copy_mode (str): 
            pointer = separate attention head picks the input token to copy
            cross_attention = copy with the last decoder layer's own attention over input
    """

    def __init__(self, vocab_size=None, glove_matrix=None, embedding_dim=300, d_model=256, nhead=8,
                 num_layers=2, dim_feedforward=1024, dropout=0.1, max_len=256, pad_id=0,
                 freeze_embeddings=False, use_projection=True, copy_mode="pointer"):
        super().__init__()
        if copy_mode not in COPY_MODES:
            raise ValueError(f"copy_mode must be one of {COPY_MODES}, got {copy_mode!r}")
        if d_model % nhead != 0:
            raise ValueError(f"nhead={nhead} must divide d_model={d_model}")

        self.d_model = d_model
        self.pad_id = pad_id
        self.copy_mode = copy_mode

        # token embeddings for encoder and decoder, glove or random
        if glove_matrix is not None:
            self.token_embedding = nn.Embedding.from_pretrained(glove_matrix, freeze=freeze_embeddings,
                                                                padding_idx=pad_id)
            embedding_dim = glove_matrix.size(1)
        else:
            self.token_embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)
            self.token_embedding.weight.requires_grad = not freeze_embeddings

        # project 300 to the transformer width, or feed the embeddings in as they are
        if use_projection:
            self.projection = nn.Linear(embedding_dim, d_model)
        elif embedding_dim == d_model:
            self.projection = nn.Identity()
        else:
            raise ValueError(f"use_projection=False needs d_model == embedding_dim ({embedding_dim}), got {d_model}")

        self.register_buffer("positional", sinusoidal_encoding(max_len, d_model), persistent=False)
        self.dropout = nn.Dropout(dropout)

        # cross_attention copying
        custom_decoder = None
        if copy_mode == "cross_attention":
            layer = CopyAttentionDecoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
                                              dropout=dropout, batch_first=True)
            custom_decoder = nn.TransformerDecoder(layer, num_layers=num_layers, norm=nn.LayerNorm(d_model))

        self.transformer = nn.Transformer(d_model=d_model, nhead=nhead,
                                          num_encoder_layers=num_layers, num_decoder_layers=num_layers,
                                          dim_feedforward=dim_feedforward, dropout=dropout, batch_first=True,
                                          custom_decoder=custom_decoder)

        self.keyword_layer = nn.Linear(d_model, NUM_KEYWORDS)  # score for each keyword
        if copy_mode == "pointer":
            self.copy_query = nn.Linear(d_model, d_model)
        self.write_flag_layer = nn.Linear(2 * d_model, 1)      # write a keyword (1) or copy from input (0)

    def embed(self, ids):
        """
        Token ids (batch, len)

        projected embeddings + positional encoding (batch, len, d_model)
        """
        length = ids.size(1)
        if length > self.positional.size(0):
            raise ValueError(f"sequence of {length} tokens is longer than max_len={self.positional.size(0)}")
        x = self.projection(self.token_embedding(ids))
        return self.dropout(x + self.positional[:length])

    def encode(self, input_ids):
        """
        Run encoder once
        Returns the outputs and  input padding mask
        """
        source_padding = input_ids.eq(self.pad_id)  # True where the input is padding
        memory = self.transformer.encoder(self.embed(input_ids), src_key_padding_mask=source_padding)
        return memory, source_padding

    def decode(self, memory, source_padding, decoder_inputs):
        """
        Run decoder over decoder_inputs
        return probabilities of shape (batch, target_len, NUM_KEYWORDS + source_len)
        """
        target_len = decoder_inputs.size(1)
        # look ahead mask. position t may only attend to positions <= t
        look_ahead = torch.triu(torch.ones(target_len, target_len, dtype=torch.bool,
                                           device=decoder_inputs.device), diagonal=1)
        target_padding = decoder_inputs.eq(self.pad_id)

        output = self.transformer.decoder(self.embed(decoder_inputs), memory,
                                          tgt_mask=look_ahead,
                                          tgt_key_padding_mask=target_padding,
                                          memory_key_padding_mask=source_padding)

        # write head
        keyword_probability = torch.softmax(self.keyword_layer(output), dim=-1)

        # copy head
        if self.copy_mode == "pointer":
            copy_scores = torch.matmul(self.copy_query(output), memory.transpose(1, 2)) / math.sqrt(self.d_model)
            copy_scores = copy_scores.masked_fill(source_padding.unsqueeze(1), float("-inf"))
            copy_probability = torch.softmax(copy_scores, dim=-1)
        else:
            
            copy_probability = self.transformer.decoder.layers[-1].cross_attention

        copy_context = torch.matmul(copy_probability, memory)
        write_probability = torch.sigmoid(self.write_flag_layer(torch.cat([output, copy_context], dim=-1)))

        return torch.cat([write_probability * keyword_probability,
                          (1 - write_probability) * copy_probability], dim=-1)

    def forward(self, batch):
        """
        Takes batch dict from make_batch and return probability tensor
        """
        memory, source_padding = self.encode(batch["input_ids"])
        return self.decode(memory, source_padding, batch["decoder_inputs"])

    def start_decoding(self, batch):
        """
        for beam search: run the encoder once and keep what the decoder needs
        every value is a tensor with one row per question
        """
        memory, source_padding = self.encode(batch["input_ids"])
        return {"memory": memory, "source_padding": source_padding}

    def next_probabilities(self, state, decoder_inputs):
        """
        for beam search: probabilities of the next output given the outputs so far
        """
        return self.decode(state["memory"], state["source_padding"], decoder_inputs)[:, -1]

    @torch.no_grad()
    def greedy_decode(self, batch, max_steps=100):
        """
        one list of output indices per question, ending with <eos> (or cut off after max_steps)
        encoder runs once; the decoder reruns over the tokens generated so far at each step
        A keyword index k is fed back as keyword k (keywords come first in the vocab)
        a copy index is fed back as the copied input token's vocab id
        """
        input_ids = batch["input_ids"]
        memory, source_padding = self.encode(input_ids)
        batch_size = input_ids.size(0)
        eos = KEYWORDS.index("<eos>")

        decoder_inputs = torch.full((batch_size, 1), KEYWORDS.index("<sos>"), dtype=torch.long, device=input_ids.device)
        outputs = [[] for _ in range(batch_size)]
        finished = [False] * batch_size

        for _ in range(max_steps):
            probabilities = self.decode(memory, source_padding, decoder_inputs)
            choices = probabilities[:, -1].argmax(dim=-1)
            # copied positions -> the input token ids at those positions; keyword choices stay as they are
            copy_positions = (choices - NUM_KEYWORDS).clamp(min=0).unsqueeze(1)
            copied_ids = input_ids.gather(1, copy_positions).squeeze(1)
            next_ids = torch.where(choices < NUM_KEYWORDS, choices, copied_ids)

            for index, choice in enumerate(choices.tolist()):
                if not finished[index]:
                    outputs[index].append(choice)
                    finished[index] = choice == eos
            if all(finished):
                break
            decoder_inputs = torch.cat([decoder_inputs, next_ids.unsqueeze(1)], dim=1)

        return outputs

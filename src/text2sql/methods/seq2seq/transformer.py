import torch
import torch.nn as nn

# Based on https://pytorch.org/tutorials/beginner/transformer_tutorial.html
# NOTE: copy mechanism and GloVe will be fully initialized later
class TransformerSeq2Seq(nn.Module):
    """
    Transformer-based sequence-to-sequence model for text-to-SQL generation.

    Encoder processes the input that is a natural language question (and its table's column names) 
    and the decoder generates the corresponding SQL query.

    Token embedding used for inputs and outputs, and positional encoding is added to the embeddings

    final layer is a linear layer that converts the output of the decoder to the size of the output vocabulary (SQL tokens).

    Args:
        input_vocab_size (int): size of the input vocabulary (natural language tokens)
        output_vocab_size (int): size of the output vocabulary (SQL tokens)
        d_model (int): dimension of the model (hidden size)
        embedding_dim (int): dimension of the token embeddings
        nhead (int): number of attention heads in the transformer
        num_layers (int): number of encoder and decoder layers in the transformer
        dropout (float): dropout rate for regularization
        pad_id (int): index of the padding token in the vocabulary
    """
    def __init__(self, input_vocab_size, output_vocab_size, 
                 d_model=256, embedding_dim=300, nhead=8, 
                 num_layers=2, dropout=0.3, pad_id=0):

        super().__init__()

        self.d_model = d_model
        self.pad_id = pad_id

        # input output embedding (converts input and output token IDs into embedding vectors)
        # embedding dim is 300 to support GLoVe
        self.embedding_input = nn.Embedding(input_vocab_size, embedding_dim, 
                                            padding_idx=pad_id)
        self.embedding_output = nn.Embedding(output_vocab_size, embedding_dim, 
                                             padding_idx=pad_id)

        # projrct embeddings from 300 to the transformer's 256 dim (d_model)
        self.proj_input = nn.Linear(embedding_dim, d_model)
        self.proj_output = nn.Linear(embedding_dim, d_model)


        # encoder-decoder transformer model
        # encoder uses self-attention to process the question
        #  and the decoder uses self-attention and cross-attention to generate the sql tokens
        # based on the encoded input
        self.transformer = nn.Transformer(d_model=d_model, nhead=nhead,
                                          num_encoder_layers=num_layers,
                                          num_decoder_layers=num_layers,
                                          dim_feedforward=1024,
                                          dropout=dropout, batch_first=True)

        # convert decoder representations into scores for each token in the output vocabulary
        self.fc_out = nn.Linear(d_model, output_vocab_size)

    def positional_encoding(self, len, device):
        """
        Generate positional encodings for a sequence

        Sine and cosine functions of different frequencies are used to encode the position of 
        each token in the sequence (even and odd dimensions).

        Args:
            len (int): number of tokens in the sequence
            device (torch.device): device to place the encoding on

        Returns:
            torch.Tensor: positional encoding of shape (1, len, d_model)
        """

        # create a tensor of shape (len, 1) with values from 0 to len-1
        pos = torch.arange(len, device=device).unsqueeze(1)

        # selecting even embedding dimensions for 
        # sine and odd dimensions for cosine
        dimensions = torch.arange(0, self.d_model, 2, device=device)

        # calculate the angles for sin and cos functions based on the 
        # position and dimension
        angles = pos / (10000 ** (dimensions / self.d_model))

        # initialize a tensor of shape (len, d_model) to hold the positional encodings
        encoding = torch.zeros(len, self.d_model, device=device)

        # apply sin to even and cos to odd dims
        encoding[:, 0::2] = torch.sin(angles)
        encoding[:, 1::2] = torch.cos(angles)

        return encoding.unsqueeze(0)

    def forward(self, source, target):
        """
        Forward pass of the TransformerSeq2Seq model.

        Source is the tokenized natural language question and table schema
        Target is the SQL tokens given to the decoder (teacher forcing during training)

        Args:
            source (torch.Tensor): input token ID tensor of shape 
                                    (batch_size, source_seq_len)
            target (torch.Tensor): target token ID tensor of shape 
                                    (batch_size, target_seq_len)

        Returns:
            torch.Tensor: unnormalized SQL vocab prediction scores of shape 
                            (batch_size, target_seq_len, output_vocab_size)
        """
        # ignore padded tokens during attention
        source_padding = source.eq(self.pad_id)
        target_padding = target.eq(self.pad_id)

        # convert token IDs to embeddings and project to transformer dimension
        source_embed = self.proj_input(self.embedding_input(source))
        target_embed = self.proj_output(self.embedding_output(target))

        # add positional encoding so model can differentiate between tokens based on their position in the sequence
        source_embed = source_embed + self.positional_encoding(source_embed.size(1), source_embed.device)
        target_embed = target_embed + self.positional_encoding(target_embed.size(1), target_embed.device)

        # prevents decoder from attending to future tokens (create causal attention mask)
        # this stops each position from attending to subsequent positions in the target sequence

        target_mask = nn.Transformer.generate_square_subsequent_mask(target.size(1), 
                                                                        device = target_embed.device)
        
        # pass through transformer
        output = self.transformer(src = source_embed, tgt = target_embed,
                                    tgt_mask = target_mask, src_key_padding_mask = source_padding,
                                    tgt_key_padding_mask = target_padding, 
                                    memory_key_padding_mask = source_padding)

        # linear layer to convert decoder output to vocab scores
        # self.fc_out = nn.Linear(d_model, output_vocab_size)
        return self.fc_out(output)

import torch
import math
import torch.nn as nn

class TransformerSeq2Seq(nn.Module):
    def __init__(self, input_vocab_size, output_vocab_size, 
                 d_model=256, embedding_dim=300, nhead=8, 
                 num_layers=2, dropout=0.3, pad_id=0):

        super().__init__()

        self.d_model = d_model
        self.pad_id = pad_id

        # input output embedding
        self.embedding_input = nn.Embedding(input_vocab_size, embedding_dim, 
                                            padding_idx=pad_id)
        self.embedding_output = nn.Embedding(output_vocab_size, embedding_dim, 
                                             padding_idx=pad_id)

        self.proj_input = nn.Linear(embedding_dim, d_model)
        self.proj_output = nn.Linear(embedding_dim, d_model)


        self.transformer = nn.Transformer(d_model=d_model, nhead=nhead,
                                          num_encoder_layers=num_layers,
                                          num_decoder_layers=num_layers,
                                          dim_feedforward=1024,
                                          dropout=dropout, batch_first=True)

        # predict sql vocab tokens
        self.fc_out = nn.Linear(d_model, output_vocab_size)

    def positional_encoding(self, len, device):
        pos = torch.arange(len, device=device).unsqueeze(1)
        dimensions = torch.arange(0, self.d_model, 2, device=device)

        angles = pos / (10000 ** (dimensions / self.d_model))

        encoding = torch.zeros(len, self.d_model, device=device)
        encoding[:, 0::2] = torch.sin(angles)
        encoding[:, 1::2] = torch.cos(angles)
        return encoding.unsqueeze(0)

    def forward(self, source, target):
        # ignore padded tokens during attention
        source_padding = source.eq(self.pad_id)
        target_padding = target.eq(self.pad_id)

        # embed and project input
        source_embed = self.proj_input(self.embedding_input(source))
        target_embed = self.proj_output(self.embedding_output(target))

        # add positional encoding
        source_embed = source_embed + self.positional_encoding(source_embed.size(1), source_embed.device)
        target_embed = target_embed + self.positional_encoding(target_embed.size(1), target_embed.device)

        # prevents decoder from attending to future tokens

        target_mask = nn.Transformer.generate_square_subsequent_mask(target.size(1), 
                                                                        device = target_embed.device)
        
        # pass through transformer
        output = self.transformer(src = source_embed, tgt = target_embed,
                                    tgt_mask = target_mask, src_key_padding_mask = source_padding,
                                    tgt_key_padding_mask = target_padding, 
                                    memory_key_padding_mask = source_padding)

        return self.fc_out(output)

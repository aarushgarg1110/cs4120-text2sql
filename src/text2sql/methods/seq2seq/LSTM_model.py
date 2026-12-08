import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

KEYWORDS = ["<pad>", "<unk>", "<sos>", "<eos>", "<col>", "SELECT", "WHERE", "AND", "MAX", "MIN", "COUNT", "SUM", "AVG", "EQ", "GT", "LT"]
NUM_KEYWORDS = len(KEYWORDS)

class LSTM(nn.Module):
    def __init__(self, glove_matrix):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(glove_matrix, freeze=False, padding_idx=0)
        self.encoder = nn.LSTM(300, 128, batch_first=True, bidirectional=True)
        self.decoder = nn.LSTM(300, 256, batch_first=True)
        self.attention = nn.MultiheadAttention(256, num_heads=1, batch_first=True)
        self.keyword_layer = nn.Linear(512, NUM_KEYWORDS) #the score for each keyword to choose from
        self.write_flag_layer = nn.Linear(512, 1) #choose between writing a keyword or copy from question
        self.dropout = nn.Dropout(0.3)

    def forward(self, batch):
        encoder_inputs = batch["input_ids"]
        decoder_inputs = batch["decoder_inputs"]

        #encoder
        input_vector = self.dropout(self.embedding(encoder_inputs))
        packed = pack_padded_sequence(input_vector, batch["input_lengths"], batch_first=True, enforce_sorted=False)
        encoder_output, h_n = self.encoder(packed)
        encoder_output, length = pad_packed_sequence(encoder_output, batch_first=True)

        #decoder
        decoder_inputs_vector = self.dropout(self.embedding(decoder_inputs))
        decoder_output, h_n = self.decoder(decoder_inputs_vector)

        #attention
        padding = (encoder_inputs == 0)
        context, attention = self.attention(decoder_output, encoder_output, encoder_output, key_padding_mask=padding)

        #the copy machenism 
        combined_output = self.dropout(torch.cat([decoder_output, context], dim=2))
        keyword_probability = torch.softmax(self.keyword_layer(combined_output), dim=2)
        write_probability = torch.sigmoid(self.write_flag_layer(combined_output))

        return torch.cat([write_probability * keyword_probability, (1 - write_probability) * attention], dim=2)

    #beam search (decoding.py): what the decoder needs about the input, one row per question
    #(the encoder reruns at every step, the same way greedy_decode does it)
    def start_decoding(self, batch):
        return {"input_ids": batch["input_ids"], "input_lengths": batch["input_lengths"]}

    # beam search: the probabilities of the next output, given the outputs so far
    def next_probabilities(self, state, decoder_inputs):
        batch = {"input_ids": state["input_ids"], "input_lengths": state["input_lengths"], "decoder_inputs": decoder_inputs}
        return self.forward(batch)[:, -1, :]

    #use greedy algorithm to write output
    def greedy_decode(self, batch):
        input_id_lists = batch["input_ids"].tolist()
        decoder_inputs = []
        outputs = []

        for index in range(len(input_id_lists)):
            decoder_inputs.append([KEYWORDS.index("<sos>")])
            outputs.append([])

        steps = 0
        finished = 0

        while finished < len(outputs) and steps < 100:
            batch["decoder_inputs"] = torch.tensor(decoder_inputs, device=batch["input_ids"].device)
            probability = self.forward(batch)
            choices = probability[:, -1, :].argmax(dim=1).tolist() #the choice we are making at each step

            for index in range(len(choices)):
                choice = choices[index]
                outputs[index].append(choice)

                if choice < NUM_KEYWORDS:
                    #if the choice we are doing is a keyword put in the number for that keyword
                    decoder_inputs[index].append(choice)
                else:
                    #if it is a coppy, put in the vocab number for that keyword
                    decoder_inputs[index].append(input_id_lists[index][choice - NUM_KEYWORDS])

            finished = 0
            for output in outputs:
                if KEYWORDS.index("<eos>") in output:
                    finished = finished + 1

            steps = steps + 1

        return outputs

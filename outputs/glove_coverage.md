# GloVe coverage of column names

Written by scripts/glove_coverage.py. GloVe file: glove.6B.300d.txt (400,000 words). Tokens come from the shared seq2seq tokenizer (lowercased).

**99.2% of test column-name tokens are in GloVe.**

## Coverage per split

| split | column-name tokens | % in GloVe | distinct tokens | % distinct in GloVe |
|---|---|---|---|---|
| train | 199,274 | 99.3 | 7,952 | 91.8 |
| dev | 28,594 | 99.4 | 2,861 | 96.1 |
| test | 55,117 | 99.2 | 4,192 | 94.4 |

## 10 most common tokens missing from GloVe (count)

| split | missing tokens |
|---|---|
| train | ² (175), √ (58), vacator (48), sqmi (41), ¹ (37), ° (35), sspec (22), originalairdate (18), † (14), 000s (12) |
| dev | ² (17), vacator (11), ¹ (6), √ (6), sqmi (5), mslm (3), • (3), ↑ (2), assts (2), ° (2) |
| test | ² (45), sqmi (23), vacator (12), ¹ (12), √ (10), stgb (10), sspec (10), − (9), drobo (7), ° (5) |

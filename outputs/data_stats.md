# WikiSQL statistics
Written by scripts/data_stats.py.

## Size per split
| split | questions | tables | questions_per_table | median_words | max_words |
|---|---|---|---|---|---|
| train | 56,355 | 17,984 | 3.13 | 11.0 | 44 |
| dev | 8,421 | 2,630 | 3.2 | 11.0 | 58 |
| test | 15,878 | 5,069 | 3.13 | 11.0 | 43 |

## Columns per table (tables with questions)
| split | min_columns | median_columns | max_columns | pct_numeric_columns |
|---|---|---|---|---|
| train | 5 | 6.0 | 44 | 24.2 |
| dev | 5 | 6.0 | 20 | 24.8 |
| test | 5 | 6.0 | 23 | 24.5 |

## Aggregation, % of questions
| aggregation | train | dev | test |
|---|---|---|---|
| none | 72.1 | 71.5 | 71.3 |
| COUNT | 9.1 | 9.3 | 9.2 |
| MIN | 5.7 | 5.6 | 5.9 |
| MAX | 5.6 | 6.0 | 6.1 |
| AVG | 3.9 | 3.9 | 3.8 |
| SUM | 3.6 | 3.8 | 3.7 |

## WHERE conditions per question, % of questions
| where_conditions | train | dev | test |
|---|---|---|---|
| 0 | 0.8 | 0.8 | 0.8 |
| 1 | 69.4 | 68.3 | 68.2 |
| 2 | 23.7 | 24.7 | 24.4 |
| 3 | 5.4 | 5.4 | 5.6 |
| 4 | 0.8 | 0.8 | 0.9 |

## Condition operators, % of conditions
| operator | train | dev | test |
|---|---|---|---|
| = | 83.3 | 82.6 | 82.9 |
| > | 8.6 | 8.9 | 8.8 |
| < | 8.1 | 8.5 | 8.3 |

## Query templates in train (aggregation + sorted operators)
| templates | pct_covered_by_top5 | pct_covered_by_top20 |
|---|---|---|
| 198 | 75.4 | 88.7 |

## Most common templates in train
| template | questions | pct |
|---|---|---|
| none with = | 30,128 | 53.5 |
| none with = AND = | 6,050 | 10.7 |
| COUNT with = | 3,430 | 6.1 |
| MAX with = | 1,476 | 2.6 |
| MIN with = | 1,412 | 2.5 |
| none with = AND > | 1,116 | 2.0 |

## Select column named in the question, % of questions
| split | pct_select_column_in_question |
|---|---|
| train | 79.0 |
| dev | 79.7 |
| test | 79.0 |

## WHERE values found in the question (ignoring case)
| split | conditions | values_not_found | pct_found_only_ignoring_case |
|---|---|---|---|
| train | 76,729 | 0 | 28.8 |
| dev | 11,545 | 0 | 27.7 |
| test | 21,846 | 0 | 28.5 |

## Conditions on numeric columns, % of conditions
| split | pct_numeric_column | pct_greater_or_less |
|---|---|---|
| train | 26.3 | 16.7 |
| dev | 27.2 | 17.4 |
| test | 26.7 | 17.1 |

## Tables shared between splits
| splits | shared_tables |
|---|---|
| train & dev | 0 |
| train & test | 0 |
| dev & test | 0 |

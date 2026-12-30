"""Depth study: does stacking recurrent layers help?

Each variant is a 1-layer model of the LSTM vs GRU study with 2 or 3 stacked layers instead of 1, everything else
unchanged (hidden 32 per layer, window 20, 10-step output, same training, no dropout between layers):
  gru_l2, gru_l3        the GRU baseline (displacement input)               vs  gru_base (1 layer)
  lstm_b_l2, lstm_b_l3  LSTM B (displacement + acceleration input)          vs  lstm_b   (1 layer)
The 1-layer references are not retrained: their 5 seeds come from Results/lstm/.
Network, normalisation, rollout and training: Algorytms/lstm/ (RNNNet with num_layers, train.main).
"""
VARIANTS = {
    "gru_l2":    dict(cell="gru",  inp="disp",    hidden=32, window=20, layers=2, label="GRU, 2 layers"),
    "gru_l3":    dict(cell="gru",  inp="disp",    hidden=32, window=20, layers=3, label="GRU, 3 layers"),
    "lstm_b_l2": dict(cell="lstm", inp="dispacc", hidden=32, window=20, layers=2, label="LSTM B, 2 layers"),
    "lstm_b_l3": dict(cell="lstm", inp="dispacc", hidden=32, window=20, layers=3, label="LSTM B, 3 layers"),
}
REFERENCE = {"gru_l2": "gru_base", "gru_l3": "gru_base", "lstm_b_l2": "lstm_b", "lstm_b_l3": "lstm_b"}
SEEDS = range(5)

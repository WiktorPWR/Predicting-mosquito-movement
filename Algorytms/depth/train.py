"""Train one variant of the depth study with one seed: exactly the training of the LSTM vs GRU study
(Algorytms/lstm/train.py), with the variants of Algorytms/depth/model.py and results in Results/depth/.

Usage (from the repo root):
    python -m Algorytms.depth.train <variant> --seed <k> [--threads 1]
        variant: gru_l2 | gru_l3 | lstm_b_l2 | lstm_b_l3
Writes Results/depth/<variant>/seed<k>/: model.pt, history.json, train.log; resumable from checkpoint.pt.
"""
from Algorytms.common.data import RESULTS_DIR
from Algorytms.depth.model import VARIANTS
from Algorytms.lstm import train

OUT_DIR = RESULTS_DIR / "depth"

if __name__ == "__main__":
    train.main(variants=VARIANTS, out_dir=OUT_DIR)

# Projet Deep Learning

Projet PyTorch couvrant trois familles de données :

- données tabulaires : MLP sur Wine Quality ;
- images : MLP image et CNN sur CIFAR-10 ;
- séquences : RNN, LSTM, GRU et mini Seq2Seq sur corpus fra-eng simplifié.

## Installation

```bash
pip install -r requirements.txt
```

## Exécution rapide

```bash
python main.py --quick
```

Pour éviter CIFAR-10 pendant un test rapide :

```bash
python main.py --quick --skip-cnn
```

## Scripts individuels

```bash
python src/mlp_tabular.py --epochs 20
python src/cnn_images.py --epochs 2 --train-limit 5000 --test-limit 1000
python src/rnn_seq2seq.py --epochs-lm 20 --epochs-seq2seq 80
```

## Livrables

- Code source : `src/`
- Notebook principal : `notebooks/projet_deep_learning.ipynb`
- Rapport : `report/rapport_projet_deep_learning.md`
- Annexe expérimentale : `report/annexe_experimentale.md`
- Métriques : `results/metrics/`
- Figures : `results/figures/`
- Checkpoints : `results/checkpoints/`

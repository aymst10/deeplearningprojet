# Annexe expérimentale

Cette annexe regroupe les sorties produites par les scripts du projet. Les valeurs numériques exactes dépendent du device, de la graine, du nombre d'époques et de la taille des sous-ensembles utilisés pour CIFAR-10.

## Commandes de génération

```bash
python src/mlp_tabular.py --epochs 20
python src/cnn_images.py --epochs 2 --train-limit 5000 --test-limit 1000
python src/rnn_seq2seq.py --epochs-lm 20 --epochs-seq2seq 80
```

Une exécution courte de validation peut être lancée avec :

```bash
python main.py --quick
```

## Fichiers de métriques

- `results/metrics/mlp_metrics.json` : architecture, initialisation, métriques de classification, matrice de confusion, historique d'entraînement, inspection de `named_parameters()` et clés du `state_dict()`.
- `results/metrics/cnn_metrics.json` : comparaison opérations manuelles/PyTorch, résultats MLP image et variantes CNN, matrices de confusion et rapports par classe CIFAR-10.
- `results/metrics/rnn_seq2seq_metrics.json` : pertes et perplexités RNN/LSTM/GRU, norme moyenne des gradients avant clipping, pertes Seq2Seq, exemples greedy/beam search et scores BLEU.

## Figures et checkpoints

- `results/figures/cnn_feature_maps.png` : cartes de caractéristiques extraites d'une couche convolutionnelle du CNN.
- `results/checkpoints/best_mlp_tabular.pt` : meilleur MLP tabulaire sauvegardé selon le F1-score.

## Guide d'interprétation

Pour la Partie I, comparer les initialisations permet d'évaluer la stabilité de l'optimisation. Une initialisation constante peut limiter la rupture de symétrie, tandis que Xavier est généralement mieux adaptée aux couches linéaires profondes.

Pour la Partie II, la comparaison MLP/CNN doit être lue avec la matrice de confusion. Sur CIFAR-10, les confusions entre classes visuellement proches, par exemple chat/chien ou automobile/camion, sont particulièrement informatives.

Pour la Partie III, la perplexité mesure la qualité du modèle de langage, mais les exemples de décodage restent indispensables pour juger la qualité qualitative d'un système Seq2Seq. Sur un petit corpus, la mémorisation peut être forte et la généralisation limitée.

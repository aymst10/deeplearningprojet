# Conception, implémentation, comparaison et analyse critique de modèles de deep learning

## Introduction

Ce projet étudie l'adaptation des architectures de deep learning à trois familles de données réelles : données tabulaires, images et séquences. L'objectif scientifique est de montrer qu'un même paradigme d'apprentissage supervisé ne suffit pas à définir un bon modèle : la géométrie des données, leurs dépendances locales, leur temporalité et leur représentation numérique imposent des choix architecturaux différents.

Les trois parties expérimentales sont implémentées en PyTorch. La première porte sur un perceptron multicouche appliqué à Wine Quality. La deuxième compare un MLP image et des CNN sur CIFAR-10. La troisième compare RNN, LSTM et GRU, puis construit un mini système Seq2Seq sur un corpus bilingue fra-eng simplifié.

## Méthodologie générale

Les scripts du projet sont organisés dans `src/`. Les résultats sont exportés sous forme de fichiers JSON dans `results/metrics/`, les figures dans `results/figures/` et les checkpoints dans `results/checkpoints/`. Le notebook `notebooks/projet_deep_learning.ipynb` permet de lancer les expériences principales et de charger les métriques.

La reproductibilité est assurée par une graine aléatoire fixe, une sélection automatique du device CPU/GPU et une séparation claire entre préparation des données, définition des modèles, entraînement, évaluation et sauvegarde.

## Interface de visualisation interactive

Une interface frontend locale a été développée afin de faciliter l'exploration des résultats expérimentaux. Elle est accessible via le serveur local à l'adresse `http://127.0.0.1:8000/index.html`. Cette interface ne remplace pas le rapport scientifique, mais constitue un outil complémentaire de visualisation et de comparaison.

L'application est organisée sous forme de pages internes : Dashboard, MLP, CNN et Séquences. La page Dashboard présente un résumé global des meilleurs modèles et des principales métriques. La page MLP permet de filtrer les expériences par architecture et de trier les résultats selon accuracy, precision, recall ou F1-score. La page CNN permet de sélectionner dynamiquement un modèle, d'afficher ses scores détaillés et de visualiser les cartes de caractéristiques extraites du réseau convolutionnel. La page Séquences permet de comparer les perplexités des modèles RNN, LSTM et GRU, puis d'explorer les exemples de traduction générés par le modèle Seq2Seq.

Techniquement, l'interface est composée de trois fichiers principaux : `index.html`, `assets/styles.css` et `assets/app.js`. Le JavaScript charge automatiquement les métriques depuis les fichiers JSON produits par les scripts PyTorch dans `results/metrics/`. Ainsi, lorsqu'une expérience est relancée, l'utilisateur peut recharger les métriques dans l'interface sans modifier manuellement les tableaux.

Cette interface améliore la lisibilité des résultats et soutient l'analyse comparative. Elle rend visibles les différences de performance entre architectures, met en évidence les meilleurs modèles et facilite l'interprétation des sorties expérimentales, notamment pour les cartes de caractéristiques CNN et les traductions Seq2Seq.

## Partie I - MLP et données tabulaires

### Fondements théoriques

Un MLP transforme un vecteur d'entrée en prédiction par composition de couches linéaires et de non-linéarités. En PyTorch, un modèle hérite de `nn.Module`, qui enregistre les sous-modules, expose les paramètres entraînables et définit la propagation avant dans `forward`. Les gradients sont calculés par autograd à partir de la fonction de perte, puis utilisés par l'optimiseur pendant la rétropropagation.

`nn.Sequential` convient à une chaîne simple de couches, tandis qu'une classe personnalisée offre davantage de contrôle sur la logique du forward, les branches, les inspections internes ou les sorties intermédiaires. Les paramètres sont accessibles avec `named_parameters()`, et `state_dict()` contient les tenseurs nécessaires à la sauvegarde et au rechargement du modèle.

### Données et préparation

Le dataset principal est Wine Quality Red. La variable cible est transformée en classification binaire : qualité supérieure ou égale à 6 contre qualité inférieure à 6. Les variables physico-chimiques sont standardisées après séparation apprentissage/validation/test afin d'éviter toute fuite d'information.

Si le téléchargement du dataset UCI échoue, le script bascule vers le dataset Wine de scikit-learn afin de conserver un pipeline exécutable. Cette solution de secours ne modifie pas les principes méthodologiques, mais doit être signalée si elle est utilisée dans les résultats finaux.

### Implémentation et expériences

Deux architectures sont comparées : un MLP défini avec `nn.Sequential` et un MLP sous forme de classe personnalisée. Trois stratégies d'initialisation sont testées : gaussienne, constante et Xavier. Le modèle est exécuté sur le device disponible, et une vérification explicite assure que les données et les paramètres sont placés sur le même device.

Les métriques retenues sont accuracy, precision, recall, F1-score et matrice de confusion. Le meilleur modèle selon le F1-score est sauvegardé puis rechargé pour vérifier la cohérence du checkpoint.

### Analyse critique

Le MLP est pertinent pour les données tabulaires car chaque exemple est naturellement représenté par un vecteur de variables explicatives. Les couches denses peuvent apprendre des interactions non linéaires entre variables, notamment lorsque la normalisation stabilise l'optimisation.

Ses limites tiennent à l'absence d'hypothèse structurelle forte. Contrairement à un CNN pour les images ou un RNN pour les séquences, le MLP ne modélise ni localité spatiale ni ordre temporel. Sur des données tabulaires de taille modérée, il peut aussi être concurrencé par des méthodes classiques comme Random Forest, Gradient Boosting ou XGBoost, souvent très efficaces avec peu de données et des variables hétérogènes.

### Réponse de synthèse - Partie I

Un MLP bien paramétré constitue une solution pertinente pour la classification tabulaire lorsque les variables sont numériques ou correctement encodées, normalisées et suffisamment informatives. Sa flexibilité lui permet de représenter des frontières de décision non linéaires, et PyTorch facilite l'inspection des paramètres, l'initialisation, la sauvegarde et l'exécution GPU.

Cependant, cette pertinence dépend fortement de la structure statistique du dataset. Si les variables sont peu nombreuses, bruitées ou fortement déséquilibrées, un MLP peut surapprendre ou devenir instable. Il ne possède pas de biais inductif spécifique aux tables : il apprend les interactions uniquement à partir des données disponibles. L'analyse des métriques, de la matrice de confusion et des effets d'initialisation est donc nécessaire pour justifier son emploi.

## Partie II - CNN et vision par ordinateur

### Fondements théoriques

Un MLP est peu adapté aux images car il aplatit la structure spatiale. Deux pixels voisins dans l'image peuvent se retrouver éloignés dans le vecteur, et chaque poids dense est spécifique à une position. Cette représentation ignore la localité, augmente fortement le nombre de paramètres et ne partage pas les motifs visuels entre régions.

Les CNN introduisent trois idées fondamentales : localité des filtres, partage des poids et hiérarchie des représentations. Les premières couches détectent des motifs simples, tandis que les couches profondes combinent ces motifs en structures plus abstraites. La corrélation croisée 2D applique un noyau localement sur l'image. Le padding contrôle la conservation des bords, le stride règle la réduction spatiale, et le pooling agrège l'information tout en réduisant la dimension.

La taille de sortie d'une convolution est :

```text
H_out = floor((H + 2P - K) / S) + 1
W_out = floor((W + 2P - K) / S) + 1
```

où `H` et `W` sont les dimensions d'entrée, `P` le padding, `K` la taille du noyau et `S` le stride.

### Implémentation et expériences

Le script CNN implémente manuellement la corrélation croisée 2D, le max-pooling et l'average-pooling, puis compare les résultats avec les opérations PyTorch. Sur CIFAR-10, un MLP image sert de baseline, et plusieurs CNN inspirés de LeNet sont comparés : pooling max ou moyen, padding, stride, nombre de filtres et présence d'une convolution `1x1`.

Les cartes de caractéristiques sont exportées pour visualiser les activations internes. Elles permettent d'interpréter qualitativement la manière dont le CNN transforme l'image brute en représentations plus discriminantes.

### Analyse critique

Un CNN est généralement plus performant qu'un MLP sur les images parce qu'il exploite la structure spatiale locale. Le partage des poids réduit le nombre de paramètres et améliore la généralisation. Le pooling apporte une certaine robustesse aux petites translations, mais peut aussi supprimer de l'information fine.

Le padding influence la conservation des bords. Le stride accélère le calcul et réduit la taille spatiale, mais peut perdre des détails. Le nombre de filtres augmente la capacité du modèle, au prix d'un coût de calcul plus élevé. La convolution `1x1` permet de recombiner les canaux et d'enrichir les interactions sans modifier directement la résolution spatiale.

### Réponse de synthèse - Partie II

Un CNN est plus pertinent qu'un MLP pour CIFAR-10 parce que les classes d'images se distinguent par des motifs locaux organisés spatialement : contours, textures, couleurs et formes. Le CNN conserve cette géométrie pendant l'apprentissage, alors que le MLP traite l'image comme un simple vecteur.

Les choix de padding, stride, pooling et profondeur ont un effet réel sur les performances. Un padding adapté évite une réduction trop rapide des cartes, un stride trop grand peut dégrader les détails, le pooling max favorise les activations fortes tandis que le pooling moyen produit une représentation plus lissée, et la profondeur améliore la capacité de représentation si l'entraînement reste stable. L'interprétation des feature maps complète les métriques en montrant ce que le réseau encode effectivement.

## Partie III - RNN, LSTM, GRU et Seq2Seq

### Fondements théoriques

Un modèle de langage estime la probabilité d'une séquence par la règle de chaîne :

```text
P(x_1, ..., x_T) = produit_t P(x_t | x_1, ..., x_{t-1})
```

La perplexité mesure l'incertitude moyenne du modèle : plus elle est faible, plus le modèle attribue une probabilité élevée aux tokens observés. Les RNN modélisent les séquences en mettant à jour un état caché au fil du temps. La rétropropagation à travers le temps déroule le graphe récurrent sur les positions de la séquence.

Les RNN simples souffrent souvent de gradients évanescents ou explosifs. Le gradient clipping limite la norme des gradients pour stabiliser l'entraînement. Les LSTM et GRU introduisent des mécanismes de portes qui contrôlent la mémoire, l'oubli et la mise à jour de l'état caché.

### Préparation et implémentation

Le corpus utilisé est un petit corpus bilingue fra-eng simplifié, stocké dans `data/fra_eng_sample.tsv` si aucun corpus externe n'est fourni. Le pipeline construit deux vocabulaires, ajoute les tokens spéciaux `<pad>`, `<sos>`, `<eos>` et `<unk>`, applique le padding et crée des mini-lots.

Les RNN, LSTM et GRU sont comparés sur un objectif de prédiction du prochain token en français. Le modèle Seq2Seq utilise un encodeur GRU et un décodeur GRU avec teacher forcing. Deux stratégies de décodage sont testées : décodage glouton et beam search.

### Analyse critique

Le RNN simple est conceptuellement adapté aux séquences, mais il mémorise difficilement les dépendances longues. Les LSTM et GRU améliorent cette capacité grâce aux portes, tout en conservant une structure récurrente. Le GRU est souvent plus léger que le LSTM, tandis que le LSTM offre une mémoire explicite plus riche.

Le schéma encodeur-décodeur devient nécessaire lorsque l'entrée et la sortie sont deux séquences distinctes, comme en traduction. Il sépare la lecture de la phrase source et la génération de la phrase cible. Le teacher forcing accélère l'apprentissage, mais peut créer un écart entre entraînement et inférence. Le beam search explore plusieurs hypothèses et peut améliorer la qualité du décodage, mais augmente le coût de calcul.

### Réponse de synthèse - Partie III

Les architectures récurrentes modélisent efficacement une séquence réelle lorsqu'il existe une dépendance entre positions successives. Le passage du RNN simple vers le LSTM ou le GRU se justifie par la nécessité de mieux contrôler la mémoire et de stabiliser l'entraînement. Le passage vers Seq2Seq se justifie lorsque la tâche n'est plus seulement de prédire le prochain token, mais de transformer une séquence source en séquence cible.

Les résultats doivent être interprétés conjointement avec la perplexité, la stabilité des gradients, les exemples de traduction et les scores BLEU. Sur un corpus réduit, les performances peuvent sembler bonnes sur les exemples appris, mais la généralisation reste limitée. Cette limite est importante scientifiquement : elle montre qu'une architecture adaptée ne remplace pas la diversité et la taille du corpus.

## Discussion transversale finale

Le deep learning adapte ses architectures à la structure des données par des biais inductifs. Pour les données tabulaires, le MLP suppose une représentation vectorielle globale et apprend des interactions entre variables. Pour les images, le CNN exploite la localité, le partage des poids et la hiérarchie spatiale. Pour les séquences, les RNN, LSTM, GRU et Seq2Seq exploitent l'ordre temporel, la mémoire et la dépendance conditionnelle.

Le paradigme supervisé reste commun : une entrée, une cible, une fonction de perte, une rétropropagation et une optimisation. Pourtant, la manière de représenter l'entrée et de partager les paramètres change radicalement. Une image n'est pas seulement un vecteur de pixels, une phrase n'est pas seulement un sac de mots, et une table ne possède pas nécessairement de voisinage spatial ou temporel.

Ainsi, la performance ne dépend pas uniquement de la profondeur ou du nombre de paramètres. Elle dépend de l'adéquation entre l'architecture et la structure statistique des données. Le MLP, le CNN et les modèles séquentiels illustrent trois réponses différentes à une même question : comment imposer au modèle les hypothèses utiles sans limiter excessivement sa capacité d'apprentissage ?

## Conclusion

Ce projet met en évidence la nécessité de relier théorie, implémentation et expérimentation. Les MLP offrent une base flexible pour les données tabulaires, les CNN dominent les tâches visuelles grâce à leurs biais spatiaux, et les modèles récurrents restent pertinents pour les séquences lorsque la mémoire et l'ordre sont centraux.

Les limites principales concernent le coût d'entraînement, la dépendance aux hyperparamètres, la taille des datasets et l'interprétabilité partielle des représentations internes. Une analyse scientifique rigoureuse doit donc dépasser les scores bruts et expliquer pourquoi un modèle réussit, où il échoue et quelles hypothèses de données il exploite.

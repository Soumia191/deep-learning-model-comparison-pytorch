# Projet Deep Learning - EMSI

## Description

Projet académique portant sur la conception, l'implémentation, la comparaison et l'analyse critique de modèles de Deep Learning pour :

- données tabulaires ;
- images ;
- séquences textuelles.

La technologie principale utilisée est **PyTorch**. Le projet est organisé en trois parties expérimentales complémentaires, accompagnées de notebooks pédagogiques, de modèles sauvegardés, de résultats expérimentaux et d'un rapport académique final.

## Structure du projet

```text
DeepLearning_Project/
├── part1_mlp/
│   ├── train_mlp.py
│   ├── models_mlp.py
│   ├── utils_mlp.py
│   ├── notebook_mlp.ipynb
│   └── results/
├── part2_cnn/
│   ├── train_cnn.py
│   ├── models_cnn.py
│   ├── utils_cnn.py
│   ├── manual_ops.py
│   ├── notebook_cnn.ipynb
│   ├── data/
│   └── results/
├── part3_rnn/
│   ├── train_rnn.py
│   ├── models_rnn.py
│   ├── utils_text.py
│   ├── seq2seq.py
│   ├── notebook_rnn.ipynb
│   ├── data/
│   └── results/
├── requirements.txt
└── README.md
```

## Partie 1 : MLP

**Dataset :** Breast Cancer Wisconsin.

Cette partie étudie un perceptron multicouche appliqué à des données tabulaires médicales. Deux implémentations sont comparées :

- modèle `Sequential` ;
- modèle `Custom` basé sur `nn.Module`.

Trois stratégies d'initialisation sont testées :

- initialisation gaussienne ;
- initialisation constante ;
- initialisation Xavier.

Le script sauvegarde le meilleur modèle dans `part1_mlp/results/best_model.pth` et produit les métriques suivantes : accuracy, precision, recall et F1-score.

**Résultat principal :**

- Accuracy : **0.9535**
- F1-score : **0.9623**

## Partie 2 : CNN

**Dataset :** Fashion-MNIST.

Cette partie compare un MLP appliqué à des images aplaties et plusieurs architectures CNN :

- MLP image ;
- CNN inspiré de LeNet ;
- CNN amélioré ;
- expériences sur padding ;
- expériences sur stride ;
- max pooling et average pooling ;
- nombre de filtres 16/32 et 32/64 ;
- convolution 1x1.

Les opérations de corrélation croisée 2D, max pooling et average pooling sont aussi implémentées manuellement dans `manual_ops.py` puis comparées aux opérations PyTorch.

**Résultat principal :**

- Accuracy : **0.9047**
- F1-score : **0.9046**

## Partie 3 : RNN / LSTM / GRU / Seq2Seq

**Corpus :** anglais - français simplifié.

Cette partie traite la modélisation de séquences et la traduction. Elle contient :

- language modeling ;
- prédiction du prochain token ;
- perplexité ;
- gradient clipping ;
- RNN simple ;
- LSTM ;
- GRU ;
- Seq2Seq encodeur-décodeur ;
- teacher forcing ;
- greedy decoding ;
- beam search ;
- BLEU simplifié.

**Résultats principaux :**

SimpleRNN :

- Perplexité = **26.6436**

Seq2Seq :

- Perplexité = **13.4042**
- BLEU simplifié moyen = **0.4154**

## Notebooks

Les notebooks servent à la démonstration pédagogique et à la lecture guidée des résultats. Les scripts Python permettent l'exécution complète et reproductible des expériences.

- `part1_mlp/notebook_mlp.ipynb`
- `part2_cnn/notebook_cnn.ipynb`
- `part3_rnn/notebook_rnn.ipynb`

## Installation

Depuis Windows PowerShell :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Si l'activation de l'environnement virtuel est bloquée, exécuter :

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

## Exécution

Depuis la racine du projet :

```powershell
python part1_mlp\train_mlp.py
python part2_cnn\train_cnn.py
python part3_rnn\train_rnn.py
```

Pour une vérification rapide des parties 2 et 3 :

```powershell
python part2_cnn\train_cnn.py --quick --epochs 1
python part3_rnn\train_rnn.py --quick
```



## Auteur

**Soumia Abbassi**  
Ingénierie Informatique - IA & Data Science  
EMSI Casablanca  
Année universitaire 2025-2026  

**Encadré par :** Ph.D Zineb Hidila

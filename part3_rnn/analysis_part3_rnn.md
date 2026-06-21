# Analyse academique - Partie 3 RNN

## Objectif probabiliste d'un modele de langage

Un modele de langage estime la probabilite d'une sequence de tokens. Pour une phrase w1,...,wT, l'objectif probabiliste repose sur la regle de chaine : P(w1,...,wT)=produit_t P(wt | w1,...,w(t-1)). Dans l'experience, chaque modele recurrent apprend donc a predire le prochain token a partir des tokens precedents.

## Perplexite

La perplexite est l'exponentielle de la cross-entropie moyenne. Une perplexite faible indique que le modele attribue une probabilite plus elevee aux tokens observes. Le meilleur modele de langage observe est `SimpleRNN` avec une validation loss de 3.2825 et une perplexite de 26.6436.

## RNN vs LSTM vs GRU

Le RNN simple transmet un etat cache recurrent, mais il peine souvent a conserver des dependances longues a cause de gradients instables. Le LSTM ajoute des portes et une cellule memoire qui controlent l'ecriture, l'oubli et la lecture de l'information. Le GRU simplifie ce mecanisme avec moins de portes, ce qui peut donner un bon compromis entre performance, stabilite et cout de calcul.

## BPTT et gradient clipping

PyTorch applique automatiquement la retropropagation a travers le temps lorsque les modules recurrentiels sont utilises dans un graphe de calcul. La loss finale est retropropagee a travers les pas temporels deroules implicitement. Le gradient clipping avec `torch.nn.utils.clip_grad_norm_` limite la norme des gradients avant la mise a jour des poids, ce qui reduit le risque d'explosion des gradients.

## Preparation textuelle

Les phrases sont tokenisees en lowercase avec separation par espaces. Les vocabulaires source et cible contiennent les tokens speciaux <pad>, <unk>, <bos> et <eos>. Les phrases sont encodees en indices, completees par padding dans les mini-lots, et le token <pad> est masque dans `CrossEntropyLoss(ignore_index=pad_idx)`.

## Seq2Seq et teacher forcing

Le modele de traduction utilise un encodeur GRU qui resume la phrase anglaise dans un etat cache, puis un decodeur GRU qui genere la phrase francaise. Pendant l'entrainement, le teacher forcing fournit au decodeur le token cible precedent, ce qui stabilise l'apprentissage sur un petit corpus.

## Greedy decoding, beam search et BLEU

Le greedy decoding choisit le token le plus probable a chaque etape. Il est rapide mais peut rester bloque dans un choix local. Le beam search conserve plusieurs hypotheses et choisit la sequence ayant le meilleur score normalise. Le BLEU simplifie mesure le recouvrement d'unigrammes et de bigrammes avec la reference. Le BLEU moyen observe sur les exemples de test est 0.4154.

## Question de synthese

Les architectures recurrentes permettent de modeliser efficacement une sequence reelle en partageant des parametres sur le temps et en maintenant un etat cache qui resume le contexte. Le passage du RNN simple vers LSTM ou GRU se justifie par la necessite de mieux controler la memoire et les gradients. Pour une traduction, la prediction token par token ne suffit plus : il faut encoder une sequence source complete puis decoder une sequence cible potentiellement de longueur differente. Le schema encodeur-decodeur repond a cette contrainte et rend possible la generation conditionnelle.

## Limites observees

Le corpus fra-eng simplifie reste petit, repetitif et limite lexicalement. Les traductions montrent le fonctionnement de l'architecture mais ne representent pas une performance industrielle. Les modeles n'utilisent ni attention, ni sous-mots, ni grand corpus. Les resultats dependent aussi du faible nombre d'epochs choisi pour rester compatible CPU Windows.

Mode quick utilise : False.

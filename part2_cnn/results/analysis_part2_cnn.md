# Analyse academique - Partie 2 CNN

## Objectif experimental

Cette partie compare un MLP simple et plusieurs CNN sur Fashion-MNIST. Les images sont normalisees, puis separees en ensembles d'entrainement, de validation et de test. Le meilleur modele observe est `cnn_improved` avec une accuracy de 0.9047, une precision macro de 0.9057, un recall macro de 0.9047 et un F1-score macro de 0.9046. Le MLP obtient pour comparaison un F1-score macro de 0.8718.

## MLP vs CNN

Un MLP traite l'image comme un vecteur de 784 pixels. Cette transformation detruit la structure spatiale locale : deux pixels voisins dans l'image ne sont plus explicitement representes comme voisins dans le modele. Un CNN est plus adapte aux images, car ses filtres apprennent des motifs locaux, partagent leurs poids sur toute l'image et construisent progressivement des representations plus abstraites. Cette propriete reduit le nombre de parametres et exploite mieux les invariances locales.

## Operations manuelles

La correlation croisee 2D applique un noyau sur des fenetres locales sans retourner le filtre, ce qui correspond a l'operation utilisee par `Conv2d` dans PyTorch. Le max pooling conserve la valeur dominante d'une region et favorise les activations fortes. L'average pooling calcule une moyenne locale et produit une representation plus lisse. Les implementations manuelles ont ete comparees a PyTorch dans `manual_ops_check.json`.

## Padding, stride, pooling, filtres et convolution 1x1

Le padding preserve les bords et peut maintenir une taille spatiale plus grande, par exemple une convolution 3x3 sur une image 28x28 produit 26x26 sans padding et 28x28 avec padding 1. Le stride reduit plus rapidement la resolution ; avec stride 2, la meme convolution produit une sortie 14x14. Le pooling diminue aussi la taille spatiale et introduit une forme de robustesse aux petites translations. Augmenter les filtres de 16/32 a 32/64 augmente la capacite du modele, mais aussi le cout de calcul. La convolution 1x1 combine les canaux sans changer la resolution spatiale ; elle sert a enrichir ou reorganiser les representations inter-canaux.

## Interpretation des resultats

Les resultats sauvegardes dans `comparison_results_cnn.csv` permettent d'observer l'effet de chaque configuration. En general, les CNN devraient mieux performer que le MLP, car ils conservent la geometrie des images. Les variantes avec davantage de filtres ou une architecture amelioree peuvent obtenir un meilleur score, mais elles peuvent aussi surapprendre si le nombre d'epochs augmente sans regularisation suffisante.

## Limites

Les experiences restent volontairement simples afin de rester lisibles et executables sur CPU sous Windows. Le nombre d'epochs est limite, aucune augmentation de donnees n'est appliquee, et l'optimisation des hyperparametres reste partielle. Une validation croisee, une recherche systematique du taux d'apprentissage, une augmentation d'images et un suivi plus fin du surapprentissage amelioreraient la robustesse de l'etude.

Mode quick utilise : False.

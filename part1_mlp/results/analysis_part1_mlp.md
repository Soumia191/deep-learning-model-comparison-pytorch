# Analyse critique - Partie 1 MLP

L'experimentation porte sur le jeu de donnees Breast Cancer Wisconsin, un dataset tabulaire de taille moderee comprenant trente variables numeriques. La normalisation par StandardScaler est indispensable, car les mesures cliniques n'ont pas toutes la meme echelle. Sans cette transformation, l'optimisation par descente de gradient serait dominee par les variables de grande amplitude.

Deux architectures MLP ont ete comparees : une version construite avec `nn.Sequential` et une version equivalente definie par une classe heritant de `nn.Module`. La premiere approche est concise et adaptee aux reseaux lineaires simples. La seconde est plus explicite et devient preferable lorsque l'on souhaite personnaliser le passage avant, ajouter des branches ou inspecter plus finement les couches.

Les initialisations testees montrent que le choix des poids initiaux influence la stabilite de l'apprentissage. L'initialisation constante est generalement moins favorable, car elle peut limiter la differenciation des neurones au debut de l'entrainement. Les initialisations gaussienne et Xavier sont plus adaptees aux reseaux profonds, Xavier etant particulierement pertinente pour maintenir une variance plus stable des activations.

Le meilleur modele observe est `sequential` avec l'initialisation `gaussian`. Il obtient une accuracy de test de 0.9535, une precision de 0.9808, un recall de 0.9444 et un F1-score de 0.9623.

Ces resultats doivent toutefois etre interpretes avec prudence. Le dataset reste relativement petit ; une variation du split peut modifier les scores. De plus, l'accuracy seule est insuffisante dans un contexte medical, car les faux negatifs peuvent avoir un cout clinique important. Le recall et la matrice de confusion doivent donc etre examines attentivement. Une amelioration possible consisterait a utiliser une validation croisee stratifiee, a tester une regularisation plus fine et a comparer le MLP a des modeles classiques tels que la regression logistique ou les forets aleatoires.

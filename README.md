# 🛒 OTTO Recommender System

Système de recommandation **multi-objectifs** pour la compétition Kaggle [OTTO – Multi-Objective Recommender System](https://www.kaggle.com/competitions/otto-recommender-system). À partir de l'historique d'une session de navigation e-commerce, le modèle prédit les **20 prochains articles** que l'utilisateur va **cliquer**, **ajouter au panier** et **commander**.

L'approche suit un schéma classique en deux étapes : **génération de candidats par co-visitation**, puis **reranking avec LightGBM LambdaRank**.

![Score Kaggle](https://img.shields.io/badge/Kaggle%20Private-0.55721-20BEFF?logo=kaggle&logoColor=white)
![Score Kaggle public](https://img.shields.io/badge/Kaggle%20Public-0.55811-20BEFF?logo=kaggle&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-LambdaRank-2E8B57)

---

## 🏗️ Architecture du modèle

![Architecture du modèle](images/model_architecture.png)

| Étape | Description |
|---|---|
| **1. Données** | 20 % des sessions du train (deux blocs de 10 %, `session % 100`) et 100 % du test, convertis en Parquet compact (`int32`/`int8`). |
| **2. Validation temporelle** | Les événements avant la dernière semaine servent à construire les matrices ; les sessions qui commencent pendant la dernière semaine sont tronquées à un point aléatoire pour fabriquer la vérité terrain. |
| **3. Co-visitation** | Trois matrices article → voisins (top-30, poids normalisés) : `time`, `type` et `buy` (voir ci-dessous). |
| **4. Candidats** | Les 30 derniers événements de la session sont pondérés (récence × type d'événement) et agrégés pour obtenir un score heuristique ; on garde les **100 meilleurs candidats par cible**. |
| **5. Features** | **26 variables** par couple (session, candidat). |
| **6. Reranker** | Un modèle **LightGBM LambdaRank par cible** (clicks, carts, orders), avec trois jeux d'hyperparamètres comparés sur un échantillon de sélection. |
| **7. Top-20** | Tri par score du reranker, complété par les articles les plus populaires si moins de 20 candidats. |
| **8. Évaluation** | Recall@20 pondéré, bootstrap pour l'intervalle de confiance, puis génération de `submission.csv`. |

### Matrices de co-visitation

| Matrice | Fenêtre | Pondération | Utilisée pour |
|---|---|---|---|
| `time` | 24 h | poids croissant avec la date | clicks, carts |
| `type` | 24 h | poids selon clic / panier / commande | carts, orders |
| `buy` | 14 jours | paniers et commandes uniquement | orders |

### Les 26 features

| Groupe | Variables |
|---|---|
| Co-visitation | `f_time`, `f_type`, `f_buy`, `f_self`, `heur`, `rank` |
| Session | `n_clicks`, `n_carts`, `n_orders`, `dist_last`, `sess_len`, `sess_uniq`, `last_type` |
| Popularité (log) | `pop_clicks`, `pop_carts`, `pop_orders` |
| Statistiques article | `article_click_count`, `article_cart_count`, `article_order_count`, `click_to_cart_rate`, `cart_to_order_rate` (taux lissés) |
| Dernier article vu | `f_last_time`, `f_last_type`, `f_last_buy`, `n_src_time`, `n_src_buy` |

---

## 📊 Métrique

Moyenne pondérée des Recall@20 par type d'événement :

```
Score = 0.10 × Recall@20(clicks) + 0.30 × Recall@20(carts) + 0.60 × Recall@20(orders)
```

## 🏆 Résultats

Score obtenu sur Kaggle (soumission après la date limite) :

![Soumission Kaggle](images/kaggle_submission.jpeg)

| Version | Score |
|---|---|
| **Kaggle – Private** | **0.55721** |
| **Kaggle – Public** | **0.55811** |

Le notebook compare aussi l'heuristique de co-visitation seule, le reranker avec réglage par défaut et le reranker réglé, avec un **bootstrap** (300 tirages, IC à 95 %) pour vérifier que le gain est statistiquement solide. Les valeurs détaillées s'affichent à l'exécution (sections 7, 9 et 10).

---

## 📁 Structure du dépôt

```
.
├── OTTO_Notebook.ipynb        # Pipeline complet (données → reranker → soumission)
├── images/
│   ├── model_architecture.png # Schéma d'architecture
│   └── kaggle_submission.jpeg # Capture du score Kaggle
└── README.md
```

## 🚀 Utilisation

### 1. Prérequis

```bash
pip install numpy pandas pyarrow lightgbm kaggle
```

### 2. Données

Rejoindre la compétition sur Kaggle (accepter les règles), puis placer `train.jsonl` et `test.jsonl` dans `./otto_data` (ou définir la variable d'environnement `OTTO_DATA`). Sur **Google Colab**, le notebook télécharge les données via l'API Kaggle ; sur **Kaggle**, le dataset de la compétition est détecté automatiquement.

### 3. Exécution

Ouvrir `OTTO_Notebook.ipynb` et lancer les cellules dans l'ordre.

| Variable | Rôle |
|---|---|
| `SMOKE = True` | essai rapide sur très peu de données pour vérifier que tout s'enchaîne |
| `SMOKE = False` | calcul complet (20 % du train, tout le test) |
| `OTTO_DATA` / `OTTO_WORK` | dossiers des données et des fichiers intermédiaires |

Le fichier final est écrit dans `WORK_DIR/submission.csv`, au format attendu (`session_type`, `labels`), avec 20 articles par ligne au maximum. La dernière cellule vérifie le format par rapport à `sample_submission.csv`.

> ⚠️ Le calcul complet est gourmand en mémoire (jointures de co-visitation, 1,67 M de sessions de test). Il est traité par lots de 100 000 sessions pour limiter l'usage de la RAM.

---

## 🔭 Pistes d'amélioration

- Utiliser une plus grande part du train (au-delà de 20 %).
- Ajouter des sources de candidats supplémentaires (embeddings Word2Vec, factorisation matricielle).
- Enrichir les features (temps écoulé depuis le dernier événement, similarité d'embeddings).
- Augmenter le nombre de candidats par session ou affiner les paramètres de LambdaRank.



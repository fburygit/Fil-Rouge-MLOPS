# Fiche projet — Constantin LOSZACH Florian BURY Paul KUTZNER

## 1. Objectif métier

Prédire le risque qu'un étudiant à de tomber en dépression.

## 2. Jeu de données

- Source : Kaggle Student Depression Detection Dataset
- Volume : 4464 x 13
- Cible : Classification binaire : depression 
- Particularités : Exclusion de la feature Health_condition car trop corrélée à la cible
- Versionné avec DVC : oui

## 3. Métrique cible

- Métrique principale : ROC AUC, F1, autre
- Seuil d’acceptation : par exemple ROC AUC supérieur à 0,80
- Justification : pourquoi cette métrique plutôt qu’une autre

## 4. Stratégie de déploiement envisagée

- Blue/green, canary ou shadow
- Justification : risque métier, ground truth disponible ou différée, coût
- Rollback prévu : comment revenir à la version précédente

## 5. Répartition dans le groupe

- Qui fait quoi : DVC, MLflow, déploiement, monitoring
- Point de contact pour chaque brique

## 6. Risques identifiés

- Deux ou trois risques principaux et la mitigation prévue
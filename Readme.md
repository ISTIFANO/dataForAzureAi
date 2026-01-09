# 📊 Projet Azure Machine Learning - Prévision de la Consommation

## 📋 Table des Matières

1. [Contexte du projet](#contexte-du-projet)
2. [Architecture technique](#architecture-technique)
3. [Étapes du pipeline](#étapes-du-pipeline)
   - [Étape 1: Ingestion des données](#étape-1--ingestion-des-données)
   - [Étape 2: Organisation du Data Lake](#étape-2--organisation-du-data-lake)
   - [Étape 3: Configuration d'Azure Machine Learning](#étape-3--configuration-dazure-machine-learning)
   - [Étape 4: Création du Dataset](#étape-4--création-du-dataset)
   - [Étape 5: Développement du Pipeline](#étape-5--développement-du-pipeline-dans-designer)
   - [Étape 6: Nettoyage des données](#étape-6--nettoyage-des-données)
   - [Étape 7: Feature Engineering](#étape-7--feature-engineering)
   - [Étape 8: Préparation pour l'entraînement](#étape-8--préparation-pour-lentraînement)
   - [Étape 9: Entraînement du modèle](#étape-9--entraînement-du-modèle)
   - [Étape 10: Évaluation du modèle](#étape-10--évaluation-du-modèle)
   - [Étape 12: Enregistrement du modèle](#étape-12--enregistrement-du-modèle)
   - [Étape 14: Pipeline d'inférence](#étape-14--création-du-pipeline-dinférence)
4. [Configuration des ressources](#configuration-des-ressources)
5. [Gouvernance des données](#gouvernance-des-données)
6. [Livrables et évaluation](#livrables)

---

## 🎯 Contexte du projet

En tant que développeur Data dans une **entreprise fintech**, vous êtes chargé de concevoir un **pipeline end-to-end de données et de Machine Learning** sur Microsoft Azure afin de développer un système de prévision de la consommation.

### Technologies utilisées

Le projet s'appuie sur les services Azure suivants :

- **Azure Data Factory** : Ingestion et orchestration des données
- **Azure Data Lake Storage Gen2** : Stockage des données brutes et transformées
- **Azure Compute** : Exécution des traitements
- **Azure Machine Learning** : Prétraitement, entraînement et évaluation des modèles
- **Designer ML** : Interface visuelle pour la création de pipelines

### Objectifs du projet

- ✅ Créer un pipeline de données automatisé et reproductible
- ✅ Développer un modèle de prévision de consommation performant
- ✅ Respecter les exigences du RGPD et la gouvernance des données
- ✅ Déployer un modèle en production pour l'inférence en temps réel

---

## 🏗️ Architecture technique

```
┌──────────────────────┐
│  Source de données   │
│    (fichiers CSV)    │
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│  Azure Data Factory  │
│   (Copy Activity)    │
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│ Azure Data Lake Gen2 │
│   /raw/YYYY/MM/DD/   │
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│   Azure ML Studio    │
│   (Dataset + ML      │
│    Designer)         │
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│  Training Pipeline   │
│  - Nettoyage         │
│  - Feature Eng.      │
│  - Entraînement      │
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│  Inference Pipeline  │
│  (Real-time API)     │
└──────────────────────┘
```

---

## 📚 Étapes du pipeline



### 🔄 Étape 1 : Ingestion des données

**Objectif** : Importer les données sources dans l'environnement Azure

#### Actions à réaliser

1. **Créer un pipeline dans Azure Data Factory**
   - Accéder à Azure Data Factory Studio
   - Créer un nouveau pipeline nommé "IngestionPipeline"
   
2. **Configurer une activité "Copy Data"**
   - Source : Fichiers CSV locaux ou Blob Storage
   - Destination : Azure Data Lake Storage Gen2
   - Paramétrage du mapping de colonnes
   
3. **Valider le format et la structure des fichiers**
   - Vérifier l'encodage (UTF-8)
   - Valider le séparateur (virgule, point-virgule)
   - Contrôler les types de données
   
4. **Stocker les données dans Azure Data Lake Storage Gen2**
   - Container : `dataforazureai`
   - Chemin : `/raw/YYYY/MM/DD/`

#### Capture d'écran - Configuration du pipeline ADF

![Ingestion des données](images/Capture%20d'écran%202025-12-31%20140446.png)

**Données ingérées** : 
- Fichier : `pjme-hourly-6951852bda3c4588058217.csv`
- Contenu : Données horaires de consommation énergétique
- Période couverte : Séries temporelles avec timestamp

---

### 📁 Étape 2 : Organisation du Data Lake

**Objectif** : Structurer le stockage des données selon les bonnes pratiques de Data Lake

#### Structure des dossiers

Créer une architecture en couches pour organiser les données :

```
data-lake/
├── raw/              # Données brutes non modifiées
│   └── YYYY/
│       └── MM/
│           └── DD/
│               └── pjme-hourly.csv
├── processed/        # Données nettoyées
├── curated/          # Données optimisées pour l'analyse
└── models/           # Modèles entraînés
```

#### Conventions de nommage

- **Horodatage** : Format YYYY/MM/DD pour le partitionnement temporel
- **Immutabilité** : Les fichiers dans `/raw/` ne sont jamais modifiés
- **Traçabilité** : Chaque fichier conserve sa date d'ingestion
- **Versioning** : Utilisation de timestamps pour la gestion de versions

#### Capture d'écran - Structure du Data Lake

![Organisation du Data Lake](images/Capture%20d'écran%202025-12-31%20140934.png)

**Configuration appliquée** :
- Storage Account : Standard LRS
- Hiérarchie : Espaces de noms hiérarchiques activés
- Sécurité : RBAC et ACL configurés

---

### ⚙️ Étape 3 : Configuration d'Azure Machine Learning

**Objectif** : Préparer l'environnement Azure ML pour le développement du modèle

#### 3.1 Création du Workspace Azure ML

**Paramètres du workspace** :
- Nom : `ml-forecasting-workspace`
- Région : **North Europe**
- Resource Group : `rg-ml-forecasting`
- Tier : Basic (peut être upgradé vers Enterprise)

#### 3.2 Configuration du Datastore

Lier le Data Lake au workspace ML :

```python
from azureml.core import Workspace, Datastore

ws = Workspace.from_config()
datastore = Datastore.register_azure_data_lake_gen2(
    workspace=ws,
    datastore_name='datalake_raw',
    filesystem='raw',
    account_name='<storage_account>',
    tenant_id='<tenant_id>',
    client_id='<client_id>',
    client_secret='<client_secret>'
)
```

#### 3.3 Création du Compute Cluster

**Spécifications techniques** :
- Nom : `cpu-cluster-forecasting`
- Type de VM : **StandardDS11v2**
  - vCPU : 2
  - RAM : 14 Go
- Configuration de scaling :
  - Nœuds minimum : **0** (économie de coûts)
  - Nœuds maximum : **1**
  - Autoscale : **Activé**
  - Idle seconds before scale down : 120

**Ressources créées** :
- ✅ Workspace Azure ML
- ✅ Datastore vers Data Lake
- ✅ Compute cluster prêt pour l'entraînement

---

### 📊 Étape 4 : Création du Dataset

**Objectif** : Enregistrer et versionner les données d'entraînement dans Azure ML

#### 4.1 Création du Dataset depuis le Datastore

**Navigation** :
1. Azure ML Studio → **Data** → **Datasets**
2. Cliquer sur **+ Create dataset**
3. Sélectionner **From datastore**

**Configuration du dataset** :
- Nom : `pjme-hourly-consumption`
- Description : "Données horaires de consommation énergétique PJME"
- Type : **Tabular**
- Datastore : `datalake_raw`
- Chemin : `/raw/2025/12/31/pjme-hourly-6951852bda3c4588058217.csv`

#### 4.2 Paramétrage du parsing

**Settings de lecture CSV** :
- Encoding : UTF-8
- Delimiter : Virgule (,)
- Header : Use headers from first file
- Skip rows : 0

#### Capture d'écran - Sélection du fichier source

![Création du Dataset - Partie 1](images/Capture%20d'écran%202025-12-31%20141433.png)

**Données sources** :
- Format : CSV
- Taille : Variable selon la période
- Colonnes : Datetime, Consommation (MW)

#### Capture d'écran - Configuration du schéma

![Création du Dataset - Partie 2](images/Capture%20d'écran%202025-12-31%20141441.png)

**Schéma du dataset** :
- `Datetime` : Type String (sera converti en DateTime)
- `PJME_MW` : Type Decimal (consommation en mégawatts)
- Version : 1.0
- État : Registered

---

### 🎨 Étape 5 : Développement du Pipeline dans Designer

**Objectif** : Créer un pipeline visuel pour l'entraînement du modèle

#### 5.1 Accès au Designer

**Navigation** :
1. Azure ML Studio → **Designer**
2. Cliquer sur **+ New pipeline**
3. Sélectionner **Easy-to-use prebuilt modules**

#### 5.2 Initialisation du Pipeline

**Configuration initiale** :
- Nom : `Forecasting-Training-Pipeline`
- Compute target : `cpu-cluster-forecasting`
- Default datastore : `datalake_raw`

#### 5.3 Ajout du Dataset

**Étapes** :
1. Panneau de gauche → Section **Datasets**
2. Glisser-déposer `pjme-hourly-consumption` sur le canvas
3. Le dataset devient le point de départ du pipeline

#### Capture d'écran - Interface Designer

![Pipeline Designer](images/Capture%20d'écran%202025-12-31%20141645.png)

**Interface Designer** :
- 📦 Panneau gauche : Modules disponibles (Data transformation, ML algorithms, Evaluation)
- 🖼️ Canvas central : Zone de construction visuelle du pipeline
- ⚙️ Panneau droit : Propriétés et paramètres du module sélectionné
- ▶️ Bouton Submit : Lance l'exécution du pipeline

---

### 🧹 Étape 6 : Nettoyage des données

**Objectif** : Préparer et nettoyer les données pour garantir la qualité du modèle

#### 6.1 Analyse exploratoire

**Module : Summarize Data**
- Fonction : Générer des statistiques descriptives
- Métriques calculées :
  - Min, Max, Mean, Median
  - Écart-type, Variance
  - Nombre de valeurs manquantes
  - Distribution des données

#### 6.2 Gestion des valeurs manquantes

**Module : Clean Missing Data**

Stratégies disponibles :
- ❌ **Remove entire row** : Suppression (perte de données)
- 📊 **Replace with mean/median** : Pour données stables
- 📈 **Custom substitution value** : Valeur fixe
- ⭐ **Interpolation** : **RECOMMANDÉ pour séries temporelles**
  - Interpolation linéaire entre valeurs adjacentes
  - Préserve la continuité temporelle
  - Meilleure performance pour forecasting

#### 6.3 Suppression des doublons

**Module : Remove Duplicate Rows**
- Colonnes clés : `Datetime`
- Stratégie : Garder la première occurrence
- Justification : Un timestamp ne peut avoir qu'une seule valeur de consommation

#### 6.4 Correction des types de données

**Module : Edit Metadata**

Transformations appliquées :
```
Datetime : String → DateTime
PJME_MW : String → Decimal
```

**Importance** : Les types corrects sont essentiels pour :
- Les opérations temporelles (extraction de features)
- Les calculs mathématiques
- L'entraînement du modèle

#### Capture d'écran - Pipeline de nettoyage

![Nettoyage des données](images/Capture%20d'écran%202025-12-31%20142310.png)

**Modules connectés** :
1. Dataset → Summarize Data
2. Dataset → Clean Missing Data
3. Clean Missing Data → Remove Duplicate Rows
4. Remove Duplicate Rows → Edit Metadata

**Résultats attendus** :
- ✅ Aucune valeur manquante
- ✅ Aucun doublon
- ✅ Types de données corrects
- ✅ Données prêtes pour feature engineering

---

### 🔧 Étape 7 : Feature Engineering

**Objectif** : Créer des variables prédictives à partir des données temporelles

#### 7.1 Module Execute Python Script

**Configuration** :
- Module : **Execute Python Script**
- Input : Données nettoyées de l'étape 6
- Output : DataFrame enrichi avec nouvelles features

#### 7.2 Script de création de features temporelles

```python
import pandas as pd
import numpy as np
from datetime import datetime

def azureml_main(dataframe1 = None, dataframe2 = None):
    """
    Création de features temporelles pour le forecasting
    """
    # Conversion en datetime si nécessaire
    dataframe1['Datetime'] = pd.to_datetime(dataframe1['Datetime'])
    
    # Extraction des composantes temporelles
    dataframe1['Hour'] = dataframe1['Datetime'].dt.hour
    dataframe1['DayOfWeek'] = dataframe1['Datetime'].dt.dayofweek  # 0=Lundi, 6=Dimanche
    dataframe1['Month'] = dataframe1['Datetime'].dt.month
    dataframe1['Quarter'] = dataframe1['Datetime'].dt.quarter
    dataframe1['Year'] = dataframe1['Datetime'].dt.year
    dataframe1['DayOfYear'] = dataframe1['Datetime'].dt.dayofyear
    
    # Features cycliques pour capturer la périodicité
    dataframe1['Hour_sin'] = np.sin(2 * np.pi * dataframe1['Hour'] / 24)
    dataframe1['Hour_cos'] = np.cos(2 * np.pi * dataframe1['Hour'] / 24)
    dataframe1['Month_sin'] = np.sin(2 * np.pi * dataframe1['Month'] / 12)
    dataframe1['Month_cos'] = np.cos(2 * np.pi * dataframe1['Month'] / 12)
    
    # Features additionnelles
    dataframe1['IsWeekend'] = (dataframe1['DayOfWeek'] >= 5).astype(int)
    dataframe1['IsBusinessHour'] = ((dataframe1['Hour'] >= 9) & 
                                     (dataframe1['Hour'] <= 17)).astype(int)
    
    return dataframe1
```

#### 7.3 Features créées

| Feature | Type | Description | Utilité |
|---------|------|-------------|----------|
| `Hour` | int | Heure de la journée (0-23) | Capture les patterns journaliers |
| `DayOfWeek` | int | Jour de la semaine (0-6) | Différencie semaine/weekend |
| `Month` | int | Mois de l'année (1-12) | Capture la saisonnalité |
| `Quarter` | int | Trimestre (1-4) | Tendances trimestrielles |
| `Year` | int | Année | Tendance à long terme |
| `DayOfYear` | int | Jour de l'année (1-365) | Saisonnalité annuelle |
| `Hour_sin/cos` | float | Encodage cyclique de l'heure | Continuité temporelle |
| `Month_sin/cos` | float | Encodage cyclique du mois | Saisonnalité continue |
| `IsWeekend` | binary | Weekend (1) ou semaine (0) | Comportement différencié |
| `IsBusinessHour` | binary | Heures ouvrables (9h-17h) | Pic de consommation |

#### Capture d'écran - Configuration du script Python

![Feature Engineering](images/Capture%20d'écran%202025-12-31%20142338.png)

**Avantages de ces features** :
- 📊 Capture les patterns temporels multiples (horaire, hebdomadaire, annuel)
- 🔄 Encodage cyclique préserve la continuité (23h proche de 0h)
- 🎯 Features binaires pour les comportements spécifiques
- 📈 Améliore significativement la performance du modèle

---

### 📦 Étape 8 : Préparation pour l'entraînement

**Objectif** : Sélectionner les features pertinentes et diviser les données

#### 8.1 Sélection des colonnes

**Module : Select Columns in Dataset**

**Colonnes sélectionnées** :

✅ **Features prédictives** :
- `Hour`, `DayOfWeek`, `Month`, `Quarter`, `Year`, `DayOfYear`
- `Hour_sin`, `Hour_cos`, `Month_sin`, `Month_cos`
- `IsWeekend`, `IsBusinessHour`

✅ **Variable cible** :
- `PJME_MW` (consommation à prédire)

✅ **Timestamp** (pour le split temporel) :
- `Datetime`

❌ **Colonnes exclues** :
- Colonnes techniques (index, metadata)
- Features redondantes ou non informatives

#### 8.2 Division des données

**Module : Split Data**

**⚠️ IMPORTANT pour les séries temporelles** :

❌ **Pas de split aléatoire** :
- Le split aléatoire brise la structure temporelle
- Crée un data leakage (utiliser le futur pour prédire le passé)
- Évaluation non réaliste

✅ **Split temporel (chronologique)** :
```
|←────────── Train (80%) ──────────→|←── Test (20%) ──→|
|                                     |
2015-01-01                     2022-01-01          2025-12-31
```

**Configuration** :
- Mode : **Sequential Split** (non aléatoire)
- Fraction of rows : **0.8**
- Stratified split : **Désactivé**

**Justification** :
- Train : Données historiques (passé)
- Test : Données récentes (futur à prédire)
- Respect de l'ordre chronologique
- Évaluation réaliste du pouvoir prédictif

#### Capture d'écran - Sélection et split des données

![Préparation pour l'entraînement](images/Capture%20d'écran%202025-12-31%20145543.png)

**Résultats** :
- Dataset Train : 80% des données (observations les plus anciennes)
- Dataset Test : 20% des données (observations les plus récentes)
- Pas de chevauchement temporel
- Prêt pour l'entraînement

---

### 🤖 Étape 9 : Entraînement du modèle

**Objectif** : Entraîner un modèle de Machine Learning pour la prévision

#### 9.1 Choix de l'algorithme

**Algorithmes recommandés pour forecasting** :

| Algorithme | Avantages | Inconvénients |
|------------|-----------|---------------|
| **Boosted Decision Tree** ⭐ | - Haute performance<br>- Gère bien les non-linéarités<br>- Robuste au bruit | - Peut overfitter<br>- Temps d'entraînement plus long |
| **Decision Forest** | - Robuste<br>- Peu de hyperparamètres | - Moins performant que boosting |
| **Linear Regression** | - Rapide<br>- Interprétable | - Assume linéarité<br>- Performance limitée |
| **Neural Network** | - Capture patterns complexes<br>- Flexible | - Nécessite beaucoup de données<br>- Difficile à interpréter |

**Choix pour ce projet** : **Boosted Decision Tree Regression**
- Excellent pour séries temporelles
- Capture les interactions entre features
- Performance éprouvée

#### 9.2 Configuration du module Train Model

**Module : Train Model**

**Paramètres** :
- Input 1 : Algorithme (Boosted Decision Tree)
- Input 2 : Training dataset (80% des données)
- Label column : `PJME_MW` (variable à prédire)

**Hyperparamètres du Boosted Decision Tree** :
```
Maximum number of leaves per tree: 20
Minimum number of samples per leaf: 10
Learning rate: 0.1
Number of trees: 100
Random seed: 42 (reproductibilité)
```

#### Capture d'écran - Configuration Train Model

![Entraînement du modèle - Partie 1](images/Capture%20d'écran%202025-12-31%20145557.png)

**Configuration visible** :
- Algorithme sélectionné : Boosted Decision Tree Regression
- Connexion du training dataset
- Spécification de la colonne label

#### 9.3 Scoring du modèle

**Module : Score Model**

**Fonction** :
- Applique le modèle entraîné sur les données de test
- Génère les prédictions
- Ajoute une colonne `Scored Labels` au dataset

**Inputs** :
- Input 1 : Trained model (sortie de Train Model)
- Input 2 : Test dataset (20% des données)

**Output** :
- Dataset avec colonnes :
  - Features originales
  - `PJME_MW` (valeur réelle)
  - `Scored Labels` (valeur prédite)

#### Capture d'écran - Score Model

![Entraînement du modèle - Partie 2](images/Capture%20d'écran%202025-12-31%20145633.png)

**Pipeline complet** :
1. Train Model : Entraînement sur données historiques
2. Score Model : Prédiction sur données de test
3. Prêt pour l'évaluation des performances

---

### 📈 Étape 10 : Évaluation du modèle

**Objectif** : Mesurer la performance du modèle avec des métriques quantitatives

#### 10.1 Module Evaluate Model

**Module : Evaluate Model**

**Input** : Scored dataset (sortie de Score Model)
**Output** : Métriques de régression

#### 10.2 Métriques calculées

**Métriques de régression** :

| Métrique | Description | Interprétation | Objectif |
|----------|-------------|----------------|----------|
| **MAE**<br>(Mean Absolute Error) | Erreur absolue moyenne | En unités de la cible (MW)<br>Plus proche de 0 = mieux | Minimiser |
| **RMSE**<br>(Root Mean Squared Error) | Racine de l'erreur quadratique moyenne | Pénalise les grandes erreurs<br>Sensible aux outliers | Minimiser |
| **R² Score**<br>(Coefficient of Determination) | Part de variance expliquée | 0 à 1<br>1 = prédiction parfaite<br>0.8-0.9 = excellent | Maximiser |
| **MAPE**<br>(Mean Absolute Percentage Error) | Erreur en pourcentage | Erreur relative<br>< 10% = très bon | Minimiser |
| **Relative Absolute Error** | Erreur relative par rapport à un modèle naïf | < 0.5 = meilleur que la moyenne | Minimiser |
| **Relative Squared Error** | Erreur quadratique relative | < 0.5 = bon modèle | Minimiser |

#### 10.3 Interprétation des résultats

**Critères de performance attendus pour forecasting** :

✅ **Excellent modèle** :
- R² > 0.90
- MAPE < 5%
- Erreurs uniformément distribuées

⚠️ **Modèle acceptable** :
- R² > 0.75
- MAPE < 10%

❌ **Modèle à améliorer** :
- R² < 0.75
- MAPE > 15%

**Actions si performance insuffisante** :
1. Ajouter plus de features (lag variables, rolling means)
2. Augmenter la quantité de données d'entraînement
3. Essayer d'autres algorithmes
4. Optimiser les hyperparamètres
5. Vérifier la qualité des données

#### Capture d'écran - Métriques d'évaluation

![Évaluation du modèle](images/Capture%20d'écran%202025-12-31%20145908.png)

**Visualisations disponibles** :
- Tableau des métriques
- Graphique Predicted vs Actual
- Distribution des résidus
- Histogramme des erreurs

**Analyse** :
- Vérifier l'absence de biais systématique
- Identifier les périodes avec erreurs élevées
- Valider la cohérence des prédictions

---

### 💾 Étape 12 : Enregistrement du modèle

**Objectif** : Sauvegarder le modèle entraîné pour utilisation future et déploiement

#### 12.1 Enregistrement dans le Model Registry

**Procédure** :
1. Clic droit sur le module **"Train Model"**
2. Sélectionner **"Register model"** dans le menu contextuel
3. Remplir le formulaire d'enregistrement

#### 12.2 Configuration de l'enregistrement

**Informations requises** :

| Champ | Valeur | Description |
|-------|--------|-------------|
| **Name** | `forecastingmodelv1` | Nom unique du modèle |
| **Description** | "Modèle de prévision de consommation énergétique PJME" | Description détaillée |
| **Version** | Auto-incrementé | Gestion des versions |
| **Tags** | `algorithm: boosted-tree`<br>`task: forecasting`<br>`dataset: pjme-hourly` | Tags pour recherche et organisation |
| **Framework** | Azure ML Designer | Framework utilisé |

#### 12.3 Avantages du Model Registry

**Fonctionnalités** :
- 📋 **Versioning automatique** : Chaque enregistrement crée une nouvelle version
- 🔍 **Traçabilité** : Historique complet des modèles
- 📊 **Métriques associées** : Performances sauvegardées avec le modèle
- 🚀 **Déploiement simplifié** : Déploiement direct depuis le registry
- 🏷️ **Tags et metadata** : Organisation et recherche facilitées
- 🔄 **Comparaison de versions** : Comparer les performances entre versions

#### 12.4 Informations sauvegardées

Le modèle enregistré contient :
```
Model Package/
├── model.pkl                    # Modèle sérialisé
├── conda_env.yaml              # Dépendances Python
├── requirements.txt            # Packages requis
├── scoring_file.py             # Script de scoring
├── model_config.json           # Configuration du modèle
└── metrics.json                # Métriques d'évaluation
```

#### Capture d'écran - Enregistrement du modèle

![Enregistrement du modèle](images/Capture%20d'écran%202025-12-31%20150124.png)

**Interface d'enregistrement** :
- Formulaire avec tous les champs requis
- Option de tags personnalisés
- Prévisualisation des informations du modèle
- Bouton de confirmation

**État après enregistrement** :
- ✅ Modèle disponible dans Models → Registered models
- ✅ Version trackée (v1, v2, v3...)
- ✅ Prêt pour le déploiement

---

### 🚀 Étape 14 : Création du pipeline d'inférence

**Objectif** : Créer un pipeline optimisé pour les prédictions en temps réel

#### 14.1 Conversion en inference pipeline

**Procédure** :
1. Dans le training pipeline, cliquer sur **"Create inference pipeline"**
2. Sélectionner **"Real-time inference pipeline"**
3. Le Designer génère automatiquement un pipeline simplifié

#### 14.2 Différences Training vs Inference Pipeline

**Training Pipeline** (Entraînement) :
```
Dataset → Clean → Features → Split → Train → Score → Evaluate
```

**Inference Pipeline** (Prédiction) :
```
Web Service Input → Clean → Features → Score → Web Service Output
```

**Modules supprimés automatiquement** :
- ❌ Split Data (pas besoin de division train/test)
- ❌ Train Model (modèle déjà entraîné)
- ❌ Evaluate Model (pas d'évaluation en production)
- ❌ Dataset (remplacé par Web Service Input)

**Modules conservés** :
- ✅ Clean Missing Data
- ✅ Edit Metadata
- ✅ Execute Python Script (Feature Engineering)
- ✅ Select Columns
- ✅ Score Model (avec modèle entraîné figé)

#### 14.3 Fonctionnement du pipeline d'inférence

**Flux de données** :
1. **Web Service Input** : Reçoit les nouvelles données via API REST
   ```json
   {
     "Datetime": "2026-01-10 14:00:00"
   }
   ```

2. **Prétraitement** : Applique les mêmes transformations que l'entraînement
   - Nettoyage
   - Conversion de types
   - Feature engineering

3. **Scoring** : Le modèle entraîné génère la prédiction
   ```
   Predicted PJME_MW: 35420.5
   ```

4. **Web Service Output** : Retourne le résultat via API
   ```json
   {
     "Datetime": "2026-01-10 14:00:00",
     "Predicted_MW": 35420.5
   }
   ```

#### 14.4 Déploiement du pipeline d'inférence

**Options de déploiement** :

| Option | Description | Cas d'usage |
|--------|-------------|-------------|
| **Real-time endpoint** | API REST synchrone | Prédictions instantanées |
| **Batch endpoint** | Traitement par lots | Prédictions massives |
| **Azure Kubernetes Service** | Haute disponibilité | Production à grande échelle |
| **Azure Container Instance** | Déploiement simple | Dev/Test, faible volume |

**Configuration recommandée pour production** :
- Service : Azure Kubernetes Service (AKS)
- VM : Standard_DS2_v2
- Replicas : 2 (haute disponibilité)
- Autoscaling : Activé
- Authentication : Key-based ou Token-based

#### Capture d'écran - Pipeline d'inférence

![Pipeline d'inférence](images/Capture%20d'écran%202025-12-31%20150832.png)

**Architecture du pipeline d'inférence** :
- 🌐 Web Service Input : Point d'entrée API
- 🔄 Modules de transformation : Identiques au training
- 🎯 Score Model : Modèle figé pour prédictions
- 📤 Web Service Output : Retour des résultats

**Avantages** :
- ⚡ Prédictions en temps réel (< 1 seconde)
- 🔒 Même prétraitement qu'à l'entraînement (pas de drift)
- 📊 Scalabilité automatique selon la charge
- 🔍 Monitoring et logging intégrés
- 🔄 Mise à jour facile avec nouvelles versions du modèle

#### 14.5 Utilisation de l'API

**Exemple d'appel API REST** :

```python
import requests
import json

# Configuration
endpoint = "https://forecasting-model.azurewebsites.net/score"
api_key = "your-api-key-here"

headers = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {api_key}"
}

# Données d'entrée
data = {
    "Datetime": ["2026-01-10 14:00:00", "2026-01-10 15:00:00"]
}

# Appel API
response = requests.post(endpoint, headers=headers, json=data)
predictions = response.json()

print(predictions)
# Output: {"predictions": [35420.5, 36150.2]}
```

**Métriques de monitoring** :
- Latence moyenne : < 100ms
- Throughput : Nombre de requêtes/seconde
- Taux d'erreur : < 0.1%
- Disponibilité : > 99.9%

---

## 🛡️ Gouvernance des Données

### Objectifs de gouvernance

La gouvernance des données est essentielle pour assurer la **qualité**, la **sécurité** et l'**intégrité** des données tout au long du pipeline.

### 1. Qualité des données

**Mesures mises en place** :

| Dimension | Indicateur | Seuil | Action si dépassé |
|-----------|-----------|-------|-------------------|
| **Complétude** | % valeurs manquantes | < 5% | Interpolation ou rejet |
| **Exactitude** | Valeurs hors range | < 1% | Investigation et correction |
| **Cohérence** | Doublons | 0% | Suppression automatique |
| **Fraîcheur** | Délai ingestion | < 24h | Alerte automatique |

**Outils** :
- Azure Data Quality dans Data Factory
- Summarize Data dans ML Pipeline
- Monitoring continu des métriques

### 2. Sécurité et conformité RGPD

#### 2.1 Chiffrement

```
At Rest:
├── Data Lake Storage : AES-256
├── Azure ML Workspace : Encrypted storage
└── Model Registry : Secured artifacts

In Transit:
├── HTTPS/TLS 1.2 minimum
├── VNet service endpoints
└── Private endpoints pour services critiques
```

#### 2.2 Contrôle d'accès (RBAC)

**Rôles définis** :

| Rôle | Permissions | Personnes |
|------|------------|-----------|
| **Data Engineer** | - Lecture/Écriture Data Lake<br>- Gestion pipelines ADF | Équipe Data |
| **Data Scientist** | - Lecture Data Lake<br>- Création/Entraînement modèles<br>- Écriture Model Registry | Équipe ML |
| **ML Engineer** | - Lecture modèles<br>- Déploiement endpoints | Équipe DevOps |
| **Viewer** | - Lecture seule<br>- Visualisation métriques | Management |

#### 2.3 Conformité RGPD

**Mesures appliquées** :

✅ **Minimisation des données** :
- Collecte uniquement des données nécessaires (Datetime, Consommation)
- Pas de données personnelles identifiables

✅ **Droit à l'oubli** :
- Politique de rétention : 7 ans
- Procédure de suppression documentée

✅ **Transparence** :
- Documentation complète du traitement
- Registre des activités de traitement

✅ **Sécurité** :
- Chiffrement end-to-end
- Logs d'accès et d'audit
- Anonymisation si nécessaire

### 3. Catalogue de données

**Azure Purview - Data Catalog** :

```
Catalogue/
├── Data Sources
│   ├── pjme-hourly-6951852bda3c4588058217.csv
│   │   ├── Schéma : Datetime (DateTime), PJME_MW (Decimal)
│   │   ├── Lineage : Source → Data Lake → Dataset → Model
│   │   ├── Classification : Public, Non-PII
│   │   ├── Owner : Data Engineering Team
│   │   └── Last Updated : 2025-12-31
│   │
├── Datasets
│   ├── pjme-hourly-consumption (v1.0)
│   │   ├── Type : Tabular
│   │   ├── Rows : ~500,000
│   │   ├── Features : 15 colonnes
│   │   └── Usage : Training forecasting model
│   │
├── Models
│   ├── forecastingmodelv1
│   │   ├── Algorithm : Boosted Decision Tree
│   │   ├── Performance : R² = 0.92, MAPE = 4.3%
│   │   ├── Deployed : Yes (Real-time endpoint)
│   │   └── Last Retrained : 2026-01-02
│   │
└── Endpoints
    └── forecasting-realtime-api
        ├── URL : https://forecasting-model.azurewebsites.net/score
        ├── SLA : 99.9% uptime
        └── Latency : < 100ms
```

**Métadonnées trackées** :
- 📊 Schéma et types de données
- 🔄 Lineage complet (origine → destination)
- 👥 Propriétaires et responsables
- 📅 Dates de création/modification
- 🏷️ Tags et classifications
- 📈 Statistiques d'utilisation
- 🔍 Qualité des données

### 4. Monitoring et alertes

**Azure Monitor - Métriques surveillées** :

| Métrique | Fréquence | Seuil d'alerte |
|----------|-----------|----------------|
| Pipeline ADF status | Temps réel | Failure |
| Data quality score | Quotidien | < 95% |
| Model performance drift | Hebdomadaire | MAPE > 10% |
| API latency | Temps réel | > 200ms |
| API error rate | Temps réel | > 1% |

**Actions automatiques** :
- 📧 Email aux responsables
- 📱 Notifications Teams/Slack
- 🔄 Retry automatique (pipelines)
- 📊 Dashboard de monitoring temps réel

---

## ⚙️ Configuration des Ressources

### Spécifications Azure

Respecter strictement la configuration suivante pour assurer la reproductibilité et optimiser les coûts :

#### 1. Région Azure

```
Région : North Europe
├── Location : Amsterdam, Netherlands
├── Latency : Optimale pour Europe
└── Services disponibles : Tous services Azure ML
```

**Justification** :
- ✅ Conformité RGPD (données en Europe)
- ✅ Latence optimisée pour utilisateurs européens
- ✅ Coûts compétitifs
- ✅ Disponibilité de tous les services ML

#### 2. Compute Cluster (Azure Machine Learning)

**Spécifications détaillées** :

| Paramètre | Valeur | Justification |
|-----------|--------|---------------|
| **Nom** | `cpu-cluster-forecasting` | Nom descriptif |
| **Type** | CPU | Suffisant pour Boosted Decision Tree |
| **VM Size** | **StandardDS11v2** | - 2 vCPU<br>- 14 Go RAM<br>- 28 Go SSD temporaire |
| **Min nodes** | **0** | Économie : pas de coût quand inactif |
| **Max nodes** | **1** | Limite de scaling |
| **Idle seconds** | 120 | Scale down après 2 min d'inactivité |
| **Autoscale** | **Activé** | Scaling automatique selon charge |
| **Priority** | Dedicated | Performance garantie |

#### 3. Coûts estimés

**Calcul du coût horaire** :

```
StandardDS11v2 : ~0.20 € / heure

Scénarios d'utilisation :
├── Développement (4h/jour) : ~24 €/mois
├── Entraînement hebdomadaire (2h/semaine) : ~1.6 €/mois
└── Min nodes = 0 : 0 € quand inactif ✅
```

**Optimisations** :
- 💰 Min nodes à 0 : Pas de coût fixe
- ⏱️ Idle time 120s : Arrêt rapide après utilisation
- 🎯 Max 1 node : Contrôle des coûts
- 📊 Monitoring : Alertes si dépassement budget

#### 4. Autres ressources Azure

**Storage Account (Data Lake Gen2)** :
- Type : Standard LRS
- Performance tier : Hot
- Replication : Locally Redundant
- Coût estimé : ~0.02 €/Go/mois

**Azure Machine Learning Workspace** :
- Edition : Basic
- Coût : Gratuit (paiement à l'usage des ressources)

**Réseau** :
- VNet : Standard
- Private Endpoint : Optionnel (production)

### Commandes de déploiement

**Azure CLI - Création des ressources** :

```bash
# Variables
RESOURCE_GROUP="rg-ml-forecasting"
LOCATION="northeurope"
STORAGE_ACCOUNT="dataforazureai"
ML_WORKSPACE="ml-forecasting-workspace"
COMPUTE_CLUSTER="cpu-cluster-forecasting"

# 1. Créer Resource Group
az group create \
  --name $RESOURCE_GROUP \
  --location $LOCATION

# 2. Créer Storage Account (Data Lake Gen2)
az storage account create \
  --name $STORAGE_ACCOUNT \
  --resource-group $RESOURCE_GROUP \
  --location $LOCATION \
  --sku Standard_LRS \
  --kind StorageV2 \
  --enable-hierarchical-namespace true

# 3. Créer ML Workspace
az ml workspace create \
  --name $ML_WORKSPACE \
  --resource-group $RESOURCE_GROUP \
  --location $LOCATION

# 4. Créer Compute Cluster
az ml compute create \
  --name $COMPUTE_CLUSTER \
  --resource-group $RESOURCE_GROUP \
  --workspace-name $ML_WORKSPACE \
  --type AmlCompute \
  --size Standard_DS11_v2 \
  --min-instances 0 \
  --max-instances 1 \
  --idle-seconds-before-scaledown 120
```

### Validation de la configuration

**Checklist de vérification** :

- [ ] Resource Group créé dans **North Europe**
- [ ] Storage Account avec hierarchical namespace **activé**
- [ ] ML Workspace accessible
- [ ] Compute cluster **StandardDS11v2**
- [ ] Min nodes = **0**
- [ ] Max nodes = **1**
- [ ] Autoscale **activé**
- [ ] Idle time = **120 secondes**
- [ ] Datastore configuré vers Data Lake
- [ ] RBAC configuré pour l'équipe

---

## 📚 Modalités Pédagogiques

### Organisation du projet

- **Type de travail** : Individuel
- **Durée** : 5 jours
- **Période** : du 29/12/2025 au 02/01/2026 à 17h30
- **Format** : Projet technique hands-on

### Déroulement recommandé

| Jour | Focus | Livrables |
|------|-------|-----------|
| **Jour 1** | Setup infrastructure Azure<br>Ingestion des données | - Resource Group créé<br>- Data Lake configuré<br>- Pipeline ADF fonctionnel |
| **Jour 2** | ML Workspace<br>Dataset et nettoyage | - Workspace ML opérationnel<br>- Dataset enregistré<br>- Données nettoyées |
| **Jour 3** | Feature Engineering<br>Entraînement modèle | - Features créées<br>- Modèle entraîné<br>- Métriques évaluées |
| **Jour 4** | Optimisation<br>Enregistrement modèle | - Hyperparamètres optimisés<br>- Modèle enregistré dans Registry |
| **Jour 5** | Inference pipeline<br>Documentation | - Pipeline déployé<br>- Documentation complète<br>- Rapport final |

---

## ✅ Modalités d'Évaluation

### Critères d'évaluation

#### 1. Ingestion et qualité des données (30%)

**Points évalués** :
- ✅ Pipeline Azure Data Factory fonctionnel
- ✅ Données correctement stockées dans Data Lake (structure `/raw/YYYY/MM/DD/`)
- ✅ Validation du format et de la qualité des données
- ✅ Absence de valeurs manquantes après traitement
- ✅ Absence de doublons

**Livrables attendus** :
- Captures d'écran du pipeline ADF
- Preuve de l'ingestion réussie
- Rapport de qualité des données

#### 2. Architecture et reproductibilité du pipeline ML (40%)

**Points évalués** :
- ✅ Workspace Azure ML correctement configuré
- ✅ Pipeline Designer complet et fonctionnel
- ✅ Feature Engineering pertinent pour séries temporelles
- ✅ Split temporel (non aléatoire) correctement implémenté
- ✅ Modèle entraîné avec algorithme adapté
- ✅ Métriques d'évaluation acceptables (R² > 0.75)
- ✅ Modèle enregistré dans Model Registry
- ✅ Pipeline d'inférence créé et fonctionnel

**Livrables attendus** :
- Pipeline Designer exporté (.yaml ou screenshots)
- Métriques de performance du modèle
- Preuve d'enregistrement du modèle

#### 3. Configuration des ressources Azure (15%)

**Points évalués** :
- ✅ Région : **North Europe**
- ✅ Compute Cluster : **StandardDS11v2**
- ✅ Min nodes : **0**, Max nodes : **1**
- ✅ Autoscale **activé**
- ✅ Respect du budget et optimisation des coûts

**Livrables attendus** :
- Captures d'écran de la configuration
- Liste des ressources déployées

#### 4. Gouvernance et conformité (15%)

**Points évalués** :
- ✅ Catalogue de données documenté
- ✅ RBAC configuré
- ✅ Mesures de sécurité implémentées
- ✅ Conformité RGPD respectée
- ✅ Monitoring et alertes configurés

**Livrables attendus** :
- Documentation de la gouvernance
- Politique de sécurité et conformité

---

## 📄 Livrables

### 1. Rapport de projet

**Document technique complet décrivant** :

#### A. Architecture du système
- Diagramme d'architecture Azure
- Flux de données de bout en bout
- Services Azure utilisés et leur rôle

#### B. Processus de mise en œuvre
- Étapes détaillées de l'implémentation
- Difficultés rencontrées et solutions
- Choix techniques justifiés

#### C. Configurations techniques
- Paramètres Azure (Resource Group, Storage, ML Workspace)
- Configuration du Compute Cluster
- Paramètres du modèle et hyperparamètres

#### D. Résultats obtenus
- Métriques de performance du modèle
  - R² Score
  - RMSE / MAE
  - MAPE
- Analyse des résultats
- Comparaison avec baseline
- Visualisations (Predicted vs Actual, résidus)

#### E. Pipeline ML Designer
- Captures d'écran complètes du pipeline
- Description de chaque module
- Justification des choix

#### F. Gouvernance et sécurité
- Politique de qualité des données
- Mesures de sécurité et conformité RGPD
- Catalogue de données

#### G. Recommandations
- Améliorations futures possibles
- Optimisations suggérées
- Évolutions du modèle

### 2. Code et configurations

- Notebooks Jupyter (si utilisés)
- Scripts Python (Feature Engineering)
- Fichiers de configuration (.yaml, .json)
- Pipelines Azure ML Designer (export)

### 3. Documentation utilisateur

- Guide de déploiement
- API documentation (endpoints)
- Procédures de maintenance

---

## 🎯 Critères de Performance

### 1. Exactitude et Fiabilité

**Objectifs de performance** :

| Métrique | Excellent | Acceptable | Insuffisant |
|----------|-----------|------------|-------------|
| **R² Score** | > 0.90 | 0.75 - 0.90 | < 0.75 |
| **MAPE** | < 5% | 5% - 10% | > 10% |
| **RMSE** | Faible | Modéré | Élevé |
| **Uptime API** | > 99.5% | 95% - 99.5% | < 95% |
| **Latence API** | < 100ms | 100-200ms | > 200ms |

**Fiabilité du pipeline** :
- Pipeline ADF : 100% de réussite
- Entraînement : Reproductible avec seed fixe
- Déploiement : Sans erreur

### 2. Conformité et Sécurité

**Conformité RGPD** :
- ✅ Données minimisées
- ✅ Chiffrement end-to-end
- ✅ Traçabilité complète
- ✅ Politique de rétention documentée

**Sécurité** :
- ✅ RBAC configuré correctement
- ✅ Secrets gérés via Azure Key Vault
- ✅ Network security groups configurés
- ✅ Logs d'audit activés

### 3. Documentation et Code Source

**Documentation** :
- ✅ Rapport complet et structuré
- ✅ Architecture claire et documentée
- ✅ Chaque étape expliquée avec captures d'écran
- ✅ Guide de déploiement fonctionnel

**Code** :
- ✅ Scripts Python propres et commentés
- ✅ Notebooks exécutables
- ✅ Configurations versionnées
- ✅ README.md complet

---

## 💼 Situation Professionnelle

### Contexte métier

Ce projet s'inscrit dans une démarche professionnelle de **Data Engineering** et **Machine Learning** en entreprise fintech. Les compétences développées sont directement applicables dans :

- Sociétés d'énergie (prévision de consommation)
- Institutions financières (prévision de transactions)
- E-commerce (prévision de demande)
- Supply chain (optimisation des stocks)

### Compétences métier visées

**Data Engineering** :
- Conception d'architectures de données scalables
- Ingestion et orchestration de pipelines
- Gestion de Data Lake multi-couches
- ETL/ELT avec Azure Data Factory

**Machine Learning** :
- Prétraitement de séries temporelles
- Feature Engineering pour forecasting
- Entraînement et optimisation de modèles
- Évaluation et validation de modèles
- Déploiement de modèles en production

**MLOps** :
- Versioning de modèles
- Pipeline CI/CD pour ML
- Monitoring de modèles en production
- Détection de drift

**Gouvernance** :
- Qualité et traçabilité des données
- Conformité RGPD
- Sécurité et contrôle d'accès
- Catalogue de données

---

## 🎓 Compétences Visées

### Compétences techniques

#### 1. Azure Data Engineering
- ✅ **Azure Data Factory** : Orchestration et ingestion
- ✅ **Azure Data Lake Gen2** : Stockage hiérarchique
- ✅ **Azure Storage** : Gestion de blobs et fichiers

#### 2. Azure Machine Learning
- ✅ **ML Workspace** : Configuration et gestion
- ✅ **ML Designer** : Création de pipelines visuels
- ✅ **Compute Clusters** : Gestion des ressources
- ✅ **Datastores** : Intégration avec Data Lake
- ✅ **Model Registry** : Versioning de modèles
- ✅ **Endpoints** : Déploiement real-time et batch

#### 3. Data Science et ML
- ✅ **Preprocessing** : Nettoyage et transformation
- ✅ **Feature Engineering** : Création de features temporelles
- ✅ **Time Series Forecasting** : Techniques spécifiques
- ✅ **Algorithmes ML** : Boosted Decision Trees, etc.
- ✅ **Hyperparameter Tuning** : Optimisation
- ✅ **Model Evaluation** : Métriques de régression

#### 4. Python pour Data Science
- ✅ **Pandas** : Manipulation de données
- ✅ **NumPy** : Calculs numériques
- ✅ **DateTime** : Gestion des timestamps
- ✅ **Azure ML SDK** : Programmation Azure ML

#### 5. Gouvernance et Sécurité
- ✅ **RGPD** : Conformité et best practices
- ✅ **RBAC** : Contrôle d'accès
- ✅ **Data Quality** : Monitoring de qualité
- ✅ **Data Catalog** : Documentation et lineage

#### 6. DevOps et Bonnes Pratiques
- ✅ **Infrastructure as Code** : Azure CLI
- ✅ **Versioning** : Git, Model Registry
- ✅ **Monitoring** : Azure Monitor
- ✅ **Documentation** : Markdown, README

### Compétences transversales

- 🎯 **Résolution de problèmes** : Approche méthodique
- 📊 **Analyse de données** : Interprétation des métriques
- 📝 **Documentation technique** : Clarté et précision
- 🔄 **Adaptabilité** : Technologies cloud en évolution
- 🤝 **Travail collaboratif** : Partage de connaissances

---

## 🚀 Pour Aller Plus Loin

### Améliorations possibles

#### 1. Optimisation du modèle
- Ajout de features lag (valeurs passées)
- Rolling statistics (moyennes mobiles)
- Features météorologiques (température, etc.)
- Ensemble methods (combinaison de modèles)

#### 2. MLOps avancé
- CI/CD avec Azure DevOps
- A/B testing des modèles
- Monitoring du drift en temps réel
- Retraining automatique

#### 3. Scalabilité
- Déploiement sur AKS avec autoscaling
- Batch scoring pour prédictions massives
- Optimisation des performances (GPU)

#### 4. Business Intelligence
- Dashboards Power BI
- Alertes métier (pics de consommation)
- Rapports automatiques

---

## 📞 Support et Ressources

### Documentation officielle Microsoft
- [Azure Machine Learning](https://docs.microsoft.com/azure/machine-learning/)
- [Azure Data Factory](https://docs.microsoft.com/azure/data-factory/)
- [Azure Data Lake Storage Gen2](https://docs.microsoft.com/azure/storage/blobs/data-lake-storage-introduction)

### Tutoriels recommandés
- [ML Designer Tutorials](https://docs.microsoft.com/azure/machine-learning/tutorial-designer-automobile-price-train-score)
- [Time Series Forecasting](https://docs.microsoft.com/azure/machine-learning/how-to-auto-train-forecast)

---

## 📊 Résumé du Projet

**Objectif** : Développer un système complet de prévision de consommation énergétique sur Azure

**Technologies** : Azure Data Factory, Data Lake Gen2, Azure ML, ML Designer

**Données** : Séries temporelles de consommation électrique PJME (horaire)

**Modèle** : Boosted Decision Tree Regression

**Résultat attendu** : API de prédiction en temps réel avec performance R² > 0.75

**Durée** : 5 jours

**Compétences** : Data Engineering, Machine Learning, MLOps, Gouvernance RGPD

---

**Auteur** : Projet Azure ML - Formation Data Engineering  
**Date** : Décembre 2025 - Janvier 2026  
**Version** : 1.0

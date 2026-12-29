.PHONY: install data dataset features eda train evaluate all test lint report clean

install:        ## Installe l'environnement (uv)
	uv sync

data:           ## Télécharge les données brutes Kaggle dans data/raw
	uv run rr-download

dataset: data   ## Contrôle qualité + nettoyage -> data/interim/*.parquet
	uv run rr-dataset

features:       ## Table d'apprentissage -> data/processed/pairs.parquet
	uv run rr-features

eda:            ## Analyse exploratoire -> reports/figures/eda_*.png
	uv run rr-eda

train:          ## Réglage + entraînement des modèles -> models/
	uv run rr-train

evaluate:       ## Évaluation sur le jeu de test -> reports/metrics, reports/figures
	uv run rr-evaluate

all: dataset features eda train evaluate  ## Pipeline complet

test:           ## Tests unitaires
	uv run pytest -q

lint:
	uv run ruff check src tests && uv run ruff format --check src tests

report:         ## Compile le rapport PDF (nécessite les extras « report »)
	uv run --group report python reports/build_report.py

clean:
	rm -rf data/interim/* data/processed/* models/*/ spark-warehouse metastore_db

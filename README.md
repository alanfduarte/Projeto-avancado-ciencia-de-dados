# Projeto de Ciencia de Dados: Predicao de Churn em Assinaturas

## 1. Visao geral do projeto
Este repositorio apresenta um projeto end-to-end de Ciencia de Dados com foco em previsao de churn
para uma empresa de assinaturas. O objetivo e simular um ambiente real de producao, com pipeline
reprodutivel, treino de modelos, avaliacao, interpretabilidade e uma API para consumo do modelo.

## 2. Problema de negocio
Churn (cancelamento) impacta diretamente a receita recorrente. Antecipar quais clientes tem maior
risco permite a empresa executar acoes de retencao mais eficientes, reduzindo perda de receita e
melhorando a experiencia do cliente.

## 3. Arquitetura da solucao
- Ingestao de dados (CSV externo ou dataset simulado)
- Validacao e separacao entre dados raw e processed
- Feature engineering reutilizavel
- Treino de modelos e selecao automatica
- Avaliacao, interpretacao e salvamento de artefatos
- API FastAPI para predicao online

Fluxo principal:
```
data/raw -> data/processed -> treino -> artifacts -> API
```

## 4. Tecnologias utilizadas
- Python, pandas, numpy
- scikit-learn (modelos e pipeline)
- FastAPI + Uvicorn (API)
- PyYAML (configuracao)
- pytest (testes)
- Jupyter, matplotlib, seaborn (EDA)
- Docker

## 5. Como rodar o projeto
### 5.1. Instalar dependencias
```
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

### 5.2. Gerar dados raw e dataset processed
```
python -m src.data.ingestion
python -m src.features.build_features
```

Para usar um CSV externo:
```
python -m src.data.ingestion --source caminho/para/dados.csv
python -m src.features.build_features --source caminho/para/dados.csv
```

Se o CSV tiver categorias novas:
```
python -m src.data.ingestion --source caminho/para/dados.csv --allow-new-categories
python -m src.features.build_features --source caminho/para/dados.csv --allow-new-categories
```

### 5.3. Treinar modelos e salvar artefatos
```
python -m src.models.train
```

Para permitir categorias novas durante o treino:
```
python -m src.models.train --allow-new-categories
```

### 5.4. Subir a API
```
uvicorn src.api.main:app --reload
```

Exemplo de payload para /predict:
```
{
  "gender": "Female",
  "senior_citizen": 0,
  "partner": "Yes",
  "dependents": "No",
  "tenure_months": 12,
  "phone_service": "Yes",
  "internet_service": "Fiber optic",
  "contract": "Month-to-month",
  "payment_method": "Electronic check",
  "monthly_charges": 95.4,
  "total_charges": 950.2
}
```

### 5.5. Rodar testes
```
pytest
```

### 5.6. Rodar com Docker
1) Gere os artefatos localmente:
```
python -m src.models.train
```
2) Build e execute a imagem:
```
docker build -t churn-api .
docker run -p 8000:8000 churn-api
```

## 6. Resultados e metricas
Ao treinar o modelo, as metricas sao salvas em `artifacts/metrics.json` e as importancias em
`artifacts/feature_importance.csv`. O modelo final e escolhido com base em AUC na validacao e
avaliado no conjunto de teste para estimar performance real.

Principais metricas:
- AUC, F1, precision, recall e accuracy
- Trade-off precision/recall via thresholds configuraveis

## 7. Proximos passos e melhorias
- Integrar dados reais e monitoramento de drift
- Automatizar retreino com orquestracao (ex: Airflow)
- Adicionar explicabilidade avancada (ex: SHAP)
- Criar testes de contrato para a API

## Estrutura do repositorio
```
data/
  raw/
  processed/
notebooks/
  01_eda.ipynb
src/
  api/
  data/
  evaluation/
  features/
  models/
  config.py
tests/
  test_pipeline.py
configs/
  params.yaml
```

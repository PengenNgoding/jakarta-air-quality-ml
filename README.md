# jakarta-air-quality-ml

Comparative ML study and serving API: RandomForest vs ANN vs DecisionTree for Jakarta air quality prediction.

## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/train.py --model rf
uvicorn src.api:app --reload
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d "[1.2, 0.4, 3.1, 2.2]"
```

## Structure
```
src/
  data.py
  train.py
  api.py
tests/
  test_api.py
artifacts/ (created at runtime)
```

## Notes
- Add your dataset to `data/` or adapt `data.py` to fetch.
- Includes tiny unit test and CI workflow.

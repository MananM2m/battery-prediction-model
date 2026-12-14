"""Run the pipeline and a local API request from the repository root."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tempfile import TemporaryDirectory
from fastapi.testclient import TestClient
from battery_prediction.data.generator import generate
from battery_prediction.models.training import train,evaluate
from battery_prediction.api.app import create_app

if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        root=Path(tmp); data=root/'telemetry.csv'; models=root/'models'
        generate(3000,data,123); train(data,models,42)
        print(evaluate(data,models,root/'metrics.csv').to_string(index=False))
        response=TestClient(create_app(models)).post('/predict',json={'voltage':3.7,'current':.9,'temperature':25,'load_state':'medium','soc':.5})
        response.raise_for_status(); print(response.json())

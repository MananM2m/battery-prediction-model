import os
from functools import lru_cache
from pathlib import Path
from typing import Literal
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict
from battery_prediction.features.engineering import INPUTS
from battery_prediction.models.training import selected_models

class Telemetry(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    voltage: float = Field(ge=3,le=4.3)
    current: float = Field(ge=.03,le=3)
    temperature: float = Field(ge=-10,le=80)
    load_state: Literal['idle','light','medium','heavy']
    soc: float = Field(ge=0,le=1,description='State of charge, fraction from 0 to 1')
    capacity_mah: float = Field(default=3000,gt=0,description='Nominal capacity in mAh; simulation trained at 3000')

def create_app(model_dir=None):
    directory=Path(model_dir or os.environ.get('BATTERY_MODEL_DIR','models'))
    app=FastAPI(title='Battery Telemetry ML',version='2.0')
    @lru_cache(maxsize=1)
    def get_models():
        try:
            return selected_models(directory)
        except (OSError,ValueError,KeyError,EOFError) as exc:
            raise HTTPException(503,'Models unavailable or incompatible. Train models and restart service.') from exc
    @app.get('/')
    def root():
        return {'service':'Battery Telemetry ML','version':'2.0','documentation':'/docs'}
    @app.get('/health')
    def health():
        get_models()
        return {'status':'ok'}
    @app.get('/model-info')
    def model_info():
        return {'models':{target:pair[0] for target,pair in get_models().items()},'inputs':INPUTS,'synthetic':True}
    @app.post('/predict')
    def predict(telemetry:Telemetry):
        if telemetry.capacity_mah != 3000:
            raise HTTPException(422,'This model is trained only for 3000 mAh batteries.')
        models=get_models(); frame=pd.DataFrame([telemetry.model_dump()],columns=INPUTS)
        values={target:float(np.maximum(0,model.predict(frame)[0])) for target,(_,model) in models.items()}
        if not all(np.isfinite(v) for v in values.values()):
            raise HTTPException(500,'Nonfinite model prediction')
        names={target:name for target,(name,_) in models.items()}
        return {'predicted_power':values['power'],'predicted_remaining_minutes':0.0 if telemetry.soc==0 else values['minutes_left'],
                'model':names['power'] if names['power']==names['minutes_left'] else 'mixed','models':names}
    return app

app=create_app()

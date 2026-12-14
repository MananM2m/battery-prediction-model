import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

INPUTS = ['voltage','current','temperature','load_state','soc','capacity_mah']
TARGETS = ['power','minutes_left']
NUMERIC = ['voltage','current','temperature','soc','capacity_mah','power_inst','temp_current','current_squared','runtime_physics']

def engineer(df):
    x = df.loc[:, INPUTS].copy()
    x['power_inst'] = x.voltage*x.current
    x['temp_current'] = x.temperature*x.current
    x['current_squared'] = x.current**2
    x['runtime_physics'] = x.soc*x.capacity_mah/(1000*x.current.clip(lower=.03))*60
    return x

def feature_columns():
    return INPUTS.copy()

def build_preprocessor():
    return Pipeline([
        ('features', FunctionTransformer(engineer, validate=False)),
        ('columns', ColumnTransformer([
            ('numeric', StandardScaler(), NUMERIC),
            ('categorical', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ['load_state'])
        ]))
    ])

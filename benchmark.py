"""Independent educational regression benchmark; not an admissions decision model."""
import argparse
import io
import json
import urllib.request
import zipfile

import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

URL = 'https://www.kaggle.com/api/v1/datasets/download/mohansacharya/graduate-admissions'
TARGET = 'Chance of Admit'
FEATURES = ['GRE Score','TOEFL Score','University Rating','SOP','LOR','CGPA','Research']

def load_data(path=None):
    if path:
        return pd.read_csv(path)
    with urllib.request.urlopen(URL,timeout=60) as response:
        payload=response.read(5_000_001)
    if len(payload)>5_000_000:
        raise ValueError('Unexpected archive size')
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        members=[x for x in archive.infolist() if x.filename.rsplit('/',1)[-1]=='Admission_Predict.csv']
        if len(members)!=1 or members[0].file_size>1_000_000:
            raise ValueError('Expected the original 400-row Admission_Predict.csv')
        with archive.open(members[0]) as f:
            return pd.read_csv(f)

def prepare(data):
    frame=data.copy()
    frame.columns=frame.columns.str.strip()
    y=pd.to_numeric(frame[TARGET],errors='raise')
    if y.isna().any() or not y.between(0,1).all():
        raise ValueError('Expected a continuous target between 0 and 1')
    return frame[FEATURES].apply(pd.to_numeric,errors='raise'),y

def evaluate(data):
    X,y=prepare(data)
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,random_state=42)
    models={'mean_baseline':DummyRegressor(strategy='mean'),'ridge':make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),Ridge(alpha=1.0))}
    result={'train':len(ytr),'test':len(yte)}
    for name,model in models.items():
        model.fit(Xtr,ytr)
        pred=model.predict(Xte).clip(0,1)
        result[name]={'mae':mean_absolute_error(yte,pred),'rmse':root_mean_squared_error(yte,pred),'r2':r2_score(yte,pred)}
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',help='Optional approved local CSV')
    args=parser.parse_args()
    data=load_data(args.data)
    if args.data is None and len(data)!=400:
        raise ValueError('Unexpected original dataset size')
    print(json.dumps(evaluate(data),indent=2))

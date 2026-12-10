"""Clinical-only comparator on the identical source-patient partitions used for fusion."""
import argparse
import json
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from datasets.registry import ROOT
from preprocessing.splits import split_records
from preprocessing.clinical import ClinicalTransform
from evaluation.metrics import classification_metrics,bootstrap_ci,select_threshold
from training.experiments import new_run,save_result

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--dataset",choices=["duke_mri","ispy2","advanced_mri"],required=True);p.add_argument("--estimator",choices=["logistic","xgboost"],default="logistic");a=p.parse_args()
    rows=json.loads((ROOT/f"data/processed/{a.dataset}/index.json").read_text());split=split_records(rows)
    transform=ClinicalTransform().fit([rows[i] for i in split["train"]])
    transformed=[transform.transform(r) for r in rows]
    numeric=np.stack([v[0] for v in transformed]);categorical=np.stack([v[1] for v in transformed])
    onehot=OneHotEncoder(handle_unknown="ignore",sparse_output=False).fit(categorical[split["train"]]) if categorical.shape[1] else None
    x=np.concatenate([numeric,onehot.transform(categorical)],axis=1) if onehot is not None else numeric
    y=np.array([r["label"] for r in rows])
    if a.estimator=="logistic":estimator=LogisticRegression(max_iter=2000,class_weight="balanced",random_state=42)
    else:
        from xgboost import XGBClassifier
        estimator=XGBClassifier(max_depth=3,n_estimators=100,n_jobs=2,random_state=42)
    estimator.fit(x[split["train"]],y[split["train"]]);vp=estimator.predict_proba(x[split["val"]])[:,1];threshold=select_threshold(y[split["val"]],vp)
    probs=estimator.predict_proba(x[split["test"]])[:,1]
    run_id,out=new_run(a.dataset+"-clinical-"+a.estimator)
    joblib.dump({"transform":transform,"onehot":onehot,"model":estimator,"threshold":threshold},out/"clinical.joblib")
    save_result(out,{"id":run_id,"dataset":a.dataset,"status":"completed","models":[],"task":"retrospective treatment response" if a.dataset=="ispy2" else "clinical characterization","estimator":a.estimator,"metrics":classification_metrics(y[split["test"]],probs,threshold),"ci":bootstrap_ci(y[split["test"]],probs,[rows[i]["patient_id"] for i in split["test"]]),"splits":{k:[rows[i]["sample_id"] for i in idx] for k,idx in split.items()},"limitations":["Source features and prediction-time eligibility require cohort-specific adjudication","Research only; no treatment recommendation"]})
    print(out)


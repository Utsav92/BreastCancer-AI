import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

class ClinicalTransform:
    def fit(self,records):
        self.numerical=sorted({k for r in records for k,v in r.get("clinical_numeric",{}).items()})
        self.categorical=sorted({k for r in records for k in r.get("clinical_categorical",{})})
        if not self.numerical:raise ValueError("Training cohort needs documented numerical clinical features")
        x=np.array([[r.get("clinical_numeric",{}).get(k,np.nan) for k in self.numerical] for r in records],float)
        if np.isnan(x).all(0).any():raise ValueError("A clinical field has no observed training values")
        self.imputer=SimpleImputer(strategy="median").fit(x)
        self.scaler=StandardScaler().fit(self.imputer.transform(x))
        self.categories={k:sorted({str(r["clinical_categorical"][k]) for r in records if k in r.get("clinical_categorical",{})}) for k in self.categorical}
        return self
    def transform(self,r):
        x=np.array([[r.get("clinical_numeric",{}).get(k,np.nan) for k in self.numerical]],float)
        numeric=self.scaler.transform(self.imputer.transform(x))[0].astype("float32")
        cat=[]
        for k in self.categorical:
            v=str(r.get("clinical_categorical",{}).get(k,""))
            cat.append(self.categories[k].index(v)+1 if v in self.categories[k] else 0)
        return numeric,np.array(cat,dtype=np.int64)


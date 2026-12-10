from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.naive_bayes import GaussianNB

def candidates(seed=42):
    models={
        "Logistic Regression":(LogisticRegression(max_iter=3000,class_weight="balanced",random_state=seed),{"model__C":[.01,.1,1,10,100]}),
        "Support Vector Machine":(SVC(probability=True,class_weight="balanced",random_state=seed),{"model__C":[.1,1,10],"model__gamma":["scale",.01,.1]}),
        "K-Nearest Neighbors":(KNeighborsClassifier(),{"model__n_neighbors":[3,5,9,15],"model__weights":["distance","uniform"]}),
        "Decision Tree":(DecisionTreeClassifier(class_weight="balanced",random_state=seed),{"model__max_depth":[2,3,5,8],"model__min_samples_leaf":[2,5,10]}),
        "Random Forest":(RandomForestClassifier(n_estimators=150,class_weight="balanced",random_state=seed,n_jobs=2),{"model__max_depth":[3,6,None],"model__min_samples_leaf":[1,3,5]}),
        "Extra Trees":(ExtraTreesClassifier(n_estimators=150,class_weight="balanced",random_state=seed,n_jobs=2),{"model__max_depth":[3,6,None],"model__min_samples_leaf":[1,3,5]}),
        "Gradient Boosting":(GradientBoostingClassifier(random_state=seed),{"model__n_estimators":[50,100,150],"model__learning_rate":[.03,.1]}),
        "Naive Bayes":(GaussianNB(),{"model__var_smoothing":[1e-11,1e-9,1e-7]})}
    skipped=[]
    try:
        from xgboost import XGBClassifier
        models["XGBoost"]=(XGBClassifier(n_estimators=100,max_depth=3,n_jobs=2,random_state=seed,eval_metric="logloss"),{"model__max_depth":[2,3,5],"model__learning_rate":[.03,.1]})
    except ImportError:skipped.append("XGBoost unavailable: pip install -r requirements-optional.txt")
    try:
        from lightgbm import LGBMClassifier
        models["LightGBM"]=(LGBMClassifier(n_estimators=100,verbosity=-1,n_jobs=2,random_state=seed,class_weight="balanced"),{"model__num_leaves":[7,15,31],"model__learning_rate":[.03,.1]})
    except (ImportError,OSError):skipped.append("LightGBM unavailable; on macOS install libomp and optional requirements")
    return models,skipped

def pipeline(estimator,scaler="standard",selection="none"):
    transform=SelectKBest(f_classif,k=20) if selection=="select" else (PCA(n_components=.95) if selection=="pca" else "passthrough")
    return Pipeline([("impute",SimpleImputer(strategy="median")),("scale",RobustScaler() if scaler=="robust" else StandardScaler()),("select",transform),("model",estimator)])


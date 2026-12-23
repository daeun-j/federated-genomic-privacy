"""Additional CDP server fits on defense-matched shadow donors only."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from fedgfm_privacy.core.statistics import donor_scores


def fit(native,*,endpoint=50,seed=42):
    panels={}
    for cohort in ('shadow','target'):
        panel={}
        for row in donor_scores(native[cohort]):
            if str(row['round'])!=str(endpoint) or row['attack'] not in ('GA','GD','RA'):continue
            entry=panel.setdefault(row['donor_id'],{'meta':row,'features':{}})
            entry['features'][row['attack']]=float(row['score'])
        if not panel or any(set(e['features'])!={'GA','GD','RA'} for e in panel.values()):raise ValueError('Incomplete server features')
        panels[cohort]=panel
    if set(panels['shadow'])&set(panels['target']):raise ValueError('Target donors entered shadow training')
    left,right=sorted(panels['shadow']),sorted(panels['target'])
    y=np.array([int(panels['shadow'][d]['meta']['member']) for d in left]);result=[]
    for channels in [('GA',),('GA','GD','RA')]:
        x=np.array([[panels['shadow'][d]['features'][a] for a in channels] for d in left])
        z=np.array([[panels['target'][d]['features'][a] for a in channels] for d in right])
        models={'logistic':make_pipeline(StandardScaler(),LogisticRegression(C=1.,class_weight='balanced',max_iter=2000,random_state=seed)),
            'random_forest':RandomForestClassifier(n_estimators=256,max_depth=5,min_samples_leaf=3,class_weight='balanced_subsample',random_state=seed,n_jobs=1)}
        for name,model in models.items():
            model.fit(x,y)
            for donor,value in zip(right,model.predict_proba(z)[:,1]):
                result.append({**panels['target'][donor]['meta'],'attack':'adaptive_server_'+name+'_endpoint_'+'_'.join(channels)+'_audit_seed'+str(seed),
                    'score':float(value),'round':'trajectory','endpoint_round':endpoint,'observation':'server',
                    'candidate_id':'donor:'+donor,'feature_rounds':str(endpoint),'target_labels_used_for_fit_orientation_selection':False})
    return result

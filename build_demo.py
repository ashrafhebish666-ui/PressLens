"""Build an optional local browser demo. No server needed."""
import ast, json
from pathlib import Path
import numpy as np
from model.predict import load_model
m=load_model()
samples=next(ast.literal_eval(n.value) for n in ast.parse(Path('app.py').read_text()).body
             if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='samples')
weights=np.column_stack([m[0].idf_,m[1].coef_.T])
model=dict(labels=m.classes_.tolist(),bias=m[1].intercept_.tolist(),examples=samples,
           words=dict(zip(m[0].get_feature_names_out(),weights.round(9).tolist())))
Path('PressLens.html').write_text(Path('demo.template').read_text().replace('MODEL_DATA',json.dumps(model,separators=(',',':'))))

"""Compute eligibility fractions, not the unknown composition of individual samples."""
import pandas as pd
from pathlib import Path
root=Path(__file__).resolve().parent
views=pd.read_csv(root/'data/views.csv').query("split=='train'").set_index('view').images
assert views.to_dict()=={'frontal':21905,'lateral':4797}
table=pd.DataFrame([('mixed',views.sum(),views.lateral),('frontal',views.frontal,0)],columns=['pool','eligible','lateral'])
table['lateral_percent']=100*table.lateral/table.eligible
table.to_csv(root/'adaptation_pools.csv',index=False)
print(table.to_string(index=False))

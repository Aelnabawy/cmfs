"""Download the CVES files this package needs from PhysioNet (open access, Open Data Commons Attribution License v1.0).
Usage: python download_cves.py --data DIR
  subjects.csv goes to DIR; the step file of every walking test listed in
  data_derived/Gait_Steps_Features.csv goes to analysis/Steps/. Files already present are skipped."""
import argparse, os, urllib.request, csv
BASE='https://physionet.org/files/cves/1.0.0/'
ap=argparse.ArgumentParser(); ap.add_argument('--data',required=True); a=ap.parse_args()
here=os.path.dirname(os.path.abspath(__file__)); steps=os.path.join(here,'analysis','Steps')
os.makedirs(a.data,exist_ok=True); os.makedirs(steps,exist_ok=True)
def get(rel,dst):
    if os.path.exists(dst): return 'present'
    try: urllib.request.urlretrieve(BASE+rel,dst); return 'downloaded'
    except Exception as e: return f'not available ({e.__class__.__name__})'
print('subjects.csv', get('subjects.csv',os.path.join(a.data,'subjects.csv')))
with open(os.path.join(here,'data_derived','Gait_Steps_Features.csv'),newline='') as fh: names=[r[0] for r in list(csv.reader(fh))[1:] if r and r[0]]
status=[(n,get('data/walking/'+n,os.path.join(steps,n))) for n in names]
ok=sum(s in ('present','downloaded') for _,s in status)
print(f'step files: {ok} of {len(names)} available')
for n,s in status:
    if s not in ('present','downloaded'): print('  ',n,s,'(the analyses mark this walking test as missing, as in the paper)')

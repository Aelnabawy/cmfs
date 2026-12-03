"""Point every script at your own folders (run once after unzipping).
Usage: python configure_paths.py --data DIR --external DIR --out DIR
  --data      folder holding CVES subjects.csv and Gait_Steps_Features.csv (PhysioNet DOI 10.13026/C2DW96)
  --external  folder holding the external datasets (NHANES .xpt files and the PhysioNet and Skvortsov gait datasets)
  --out       folder where results, figures and intermediate files are written"""
import argparse, os, glob, shutil
ap=argparse.ArgumentParser(); ap.add_argument('--data',required=True); ap.add_argument('--external',required=True); ap.add_argument('--out',required=True); a=ap.parse_args()
here=os.path.dirname(os.path.abspath(__file__)); j=lambda *p: os.path.join(*p).replace('\\','/')
MAP=[('/home/claude/pkg/cmfs_package',here),('/home/claude/supp/CTMFS_Supplementary_Material',j(a.out,'supplementary')),('/mnt/user-data/uploads',a.data),('/mnt/user-data/outputs',a.out),('/home/claude/ext2',j(a.external,'ext2')),('/home/claude/ext',j(a.external,'ext')),
     ('/home/claude/simstudy',j(here,'simulation')),('/home/claude/bench',j(here,'benchmark')),('/home/claude/latent',j(here,'latent')),('/home/claude/fair',j(here,'benchmark')),('/home/claude/sim',j(here,'analysis')),('/home/claude/fig',j(here,'figures')),('/home/claude/tripod',j(a.out,'tripod')),('/home/claude/cmfs',here)]
n=0
for f in glob.glob(j(here,'**','*.py'),recursive=True):
    if f.endswith('configure_paths.py'): continue
    s=open(f).read(); t=s
    for old,new in MAP: t=t.replace(old,new.replace('\\','/'))
    if t!=s: open(f,'w').write(t); n+=1
for d_ in ('tripod','supplementary','CMFS_validation_work'): os.makedirs(j(a.out,d_),exist_ok=True)
src=j(here,'data_derived','Gait_Steps_Features.csv'); dst=j(a.data,'Gait_Steps_Features.csv')
if os.path.exists(src) and not os.path.exists(dst): shutil.copy(src,dst); print('copied Gait_Steps_Features.csv to the data folder')
dic=j(a.data,'files-and-variables.xlsx'); ann=j(here,'data_derived','files-and-variables_annotated.xlsx')
if os.path.exists(ann):
    if os.path.exists(dic) and os.path.getsize(dic)!=os.path.getsize(ann): os.replace(dic,j(a.data,'files-and-variables_physionet.xlsx'))
    if not os.path.exists(dic): shutil.copy(ann,dic); print('copied the annotated data dictionary to the data folder')
print(f'updated {n} scripts')

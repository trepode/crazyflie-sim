import argparse
from pathlib import Path
from analysis_core import collect,choose_example
from plots import local_plots

def main():
    ap=argparse.ArgumentParser(description='Generate local PNG plots for all EXP* folders')
    ap.add_argument('data',type=Path); ap.add_argument('--out',type=Path,default=Path('analysis_output'))
    args=ap.parse_args()
    for name,df,runs,total in collect(args.data):
        if df.empty: continue
        row,reason=choose_example(df); print(f'  Selected {row.run_id}: {reason}')
        local_plots(df,runs,row,reason,args.out/name)
if __name__=='__main__': main()

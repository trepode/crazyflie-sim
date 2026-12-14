import argparse
from pathlib import Path
from analysis_core import collect
from plots import tradeoff

def main():
    ap=argparse.ArgumentParser(description='Generate only global safety-efficiency PNG')
    ap.add_argument('data',type=Path); ap.add_argument('--out',type=Path,default=Path('analysis_output'))
    args=ap.parse_args()
    groups=[(name,df,total) for name,df,_,total in collect(args.data)]
    tradeoff(groups,args.out/'safety_efficiency_tradeoff.png')
if __name__=='__main__': main()

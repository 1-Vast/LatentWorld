"""Unpool measured suffixes in the future-distribution grouping test."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main(folder):
    df = pd.read_csv(folder/"all_pairs.csv")
    rows = []
    for row in df.itertuples():
        for action,score in zip(row.pair.split("__"), (row.first_arm,row.second_arm)):
            rows.append((row.fold,row.first,row.pair,row.seed,row.state,row.c,row.d,action,row.distance,score))
    t=pd.DataFrame(rows,columns=["fold","first","panel","seed","state","c","d","action","distance","score"])
    key=["fold","first","seed","state","c","d"]
    all_arms=t.drop(columns="panel").drop_duplicates()
    assert not all_arms.duplicated(key+["action"]).any()
    complete=all_arms.groupby(key).filter(lambda g:len(g)==3).copy()
    complete["panel"]=complete["first"]+"__all_three"
    joint=pd.concat([t,complete],ignore_index=True)
    summaries={}
    for (state,seed),r in joint.groupby(["state","seed"]):
        out={}
        for panel,g in r.groupby("panel"):
            accum=[]
            for _,block in g.groupby("fold"):
                ranked=block[["c","d","distance"]].drop_duplicates().sort_values(["distance","c","d"])
                n=len(ranked)//2
                if not n or ranked.distance.max()==ranked.distance.min():
                    continue
                for name,z in [("near",ranked.iloc[:n]),("far",ranked.iloc[-n:])]:
                    avg=block.merge(z,on=["c","d","distance"]).groupby("action").score.mean()
                    accum.append(avg.rename(name))
            results={}
            if accum:
                tab=pd.DataFrame(accum).groupby(level=0).mean().T
                results=tab.to_dict(orient="index")
            out[panel]=dict(eligible_clone_pairs=len(g[["fold","c","d"]].drop_duplicates()),
                            rankable_blocks=len(accum)//2,per_action=results,
                            near_below_far_on_every_arm=bool((tab.near<tab.far).all()) if accum else None)
        summaries.setdefault(state,{})[str(seed)]=out
    (folder/"arms.json").write_text(json.dumps(summaries,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    main(parser.parse_args().folder)

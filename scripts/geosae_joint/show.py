"""python show.py <name> [...]: tables of results, averaged over seeds."""
import sys, glob, os
import pandas as pd
root = os.path.expanduser("~/orcd/scratch/osv5m-geosae/joint/")
t = pd.concat([pd.read_csv(f).assign(run=n) for n in sys.argv[1:] for f in sorted(glob.glob(f"{root}{n}-part*.csv"))])
g = t.groupby(["run", "variant"], sort=False).mean(numeric_only=True).drop(columns="seed")
g.insert(0, "seeds", t.groupby(["run", "variant"], sort=False).size())
pd.set_option("display.width", 250)
print(g.round(3).T.to_string())

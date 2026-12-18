"""Reproduce the twelve first-stream panels and all their sensitivity settings."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scripts.witw.embed import TASKS, ARMS, SETTINGS, schedule, frozen, project, read, check


def verify(archive, folder):
    lock = read(folder/"sealed.json")
    source = frozen(archive,"features")
    first = schedule()[0]
    with TemporaryDirectory() as tmp:
        total = 0
        for scope,fold,n in TASKS:
            name=f'{fold}/query/seed{first["initialization"]}.npz'
            src=archive/"base"/"features"/scope/name
            target=Path(tmp)/f"{scope}-{fold}-01.npz"
            orig, = [r for r in lock["files"] if r["archive"]==target.name]
            check(folder/target.name,orig["projection"])
            assert source[scope][name]==orig["source"]
            project((src,orig["source"],target,n,(scope,fold,1)))
            with np.load(target,allow_pickle=False) as a,np.load(folder/target.name,allow_pickle=False) as b:
                np.testing.assert_array_equal(a["ids"],b["ids"])
                for arm in ARMS:
                    for opt in range(len(SETTINGS)):
                        key=f"{arm}_{opt}"
                        np.testing.assert_array_equal(a[key],b[key])
                        total+=1
    print(total,"first-stream maps reproduced coordinate for coordinate")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive",type=Path)
    cli.add_argument("projections",type=Path)
    a=cli.parse_args()
    verify(a.archive,a.projections)

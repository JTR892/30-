"""Read only opaque IDs and lossless image arrays from the model-facing cache."""
import csv
import re
from pathlib import Path

import numpy as np

FIELDS=['sample_id','array_file']


class MaskedArrayDataset:
    """No target labels, source paths, XML or private reference lookup is loaded."""
    def __init__(self, root):
        self.root=Path(root).resolve()
        with (self.root/'samples.csv').open(encoding='utf-8',newline='') as f:
            reader=csv.DictReader(f)
            if reader.fieldnames!=FIELDS:raise ValueError('Model manifest must contain only sample_id,array_file')
            self.samples=list(reader)
        seen=set()
        for row in self.samples:
            if None in row or any(value is None for value in row.values()):
                raise ValueError('Each model manifest row must have exactly two fields')
            ident=row['sample_id']
            if not re.fullmatch(r's_[0-9a-f]{32}',ident) or ident in seen:
                raise ValueError('Sample IDs must be unique opaque identifiers')
            seen.add(ident)
            if row['array_file']!='arrays/'+ident+'.npy':raise ValueError('Unexpected array path')
            p=self.root/row['array_file']
            if p.is_symlink() or p.parent.is_symlink() or not p.resolve().is_relative_to(self.root):
                raise ValueError('Model view must contain its own arrays, not source links')
            if not p.is_file():raise ValueError('Missing model array')

    def __len__(self):return len(self.samples)

    def __getitem__(self,index):
        array=np.load(self.root/self.samples[index]['array_file'],allow_pickle=False)
        if array.ndim!=2 or array.dtype!=np.uint16:
            raise ValueError('Expected a single-channel uint16 image array')
        return array

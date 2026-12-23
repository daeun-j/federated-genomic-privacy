"""Exact-order bounded-memory aggregation; retain sums instead of donor copies."""
from collections import defaultdict

class StreamingSum:
    def __init__(self):self.total=None
    def append(self,update):
        if self.total is None:self.total={k:0+v for k,v in update.items()}
        else:
            for k,v in update.items():self.total[k].add_(v)

class StreamingSites:
    def __init__(self,grouping,config,local):
        self.totals=defaultdict(int);self.seen=defaultdict(int);self.values={}
        for key,group in sorted(grouping.items()):
            self.totals[key[0]]+=1 if config['local_training_unit']=='donor' else len(group)
        if local:
            for key in sorted(set(local)-set(grouping)):self.totals[key[0]]+=1
    def add(self,site,update,weight):
        factor=weight/self.totals[site]
        if site not in self.values:self.values[site]={k:0+v*factor for k,v in update.items()}
        else:
            for k,v in update.items():self.values[site][k].add_(v*factor)
        self.seen[site]+=weight
    def items(self):
        if dict(self.seen)!=dict(self.totals):raise ValueError('Streaming site normalizers differ from observed weights')
        return self.values.items()

from pathlib import Path
import torch
import pandas as pd
from torch_geometric.datasets import Planetoid
from torch_geometric.utils import degree, homophily
ROOT=Path(__file__).resolve().parents[1]
ART=ROOT/'artifacts'
NAMES={'cora':'Cora','citeseer':'CiteSeer','pubmed':'PubMed'}

def setup():
    for p in ['models','metrics','figures','checkpoints']:
        (ART/p).mkdir(parents=True,exist_ok=True)
    (ROOT/'data/processed').mkdir(parents=True,exist_ok=True)

def normalize(x):
    x=x.float(); return x/x.abs().sum(1,keepdim=True).clamp_min(1e-12)

def load_data():
    out={}
    for k,n in NAMES.items():
        d=Planetoid(str(ROOT/'data/raw/Planetoid'),n,split='public')[0]
        assert torch.isfinite(d.x).all()
        assert not ((d.train_mask & d.val_mask)|(d.train_mask & d.test_mask)|(d.val_mask & d.test_mask)).any()
        assert d.edge_index.min()>=0 and d.edge_index.max()<d.num_nodes
        out[k]=d
    return out

def analyze(data):
    rows=[]
    for k,d in data.items():
        deg=degree(d.edge_index[0],d.num_nodes)
        rows.append(dict(dataset=k,nodes=d.num_nodes,edges=d.num_edges,features=d.num_node_features,classes=int(d.y.max())+1,isolated=int((deg==0).sum()),homophily=float(homophily(d.edge_index,d.y)),sparsity=float((d.x==0).float().mean())))
    df=pd.DataFrame(rows); df.to_csv(ART/'metrics/dataset_statistics.csv',index=False); return df

def combine(data):
    g={'features':{},'metadata':{}}; edges=[]; offset=0; co=0
    keys=['y_local','y_global','dataset_id','local_node_id','train_mask','val_mask','test_mask']; parts={k:[] for k in keys}
    for i,(k,d) in enumerate(data.items()):
        n=d.num_nodes; c=int(d.y.max())+1
        g['features'][k]=d.x; g['metadata'][k]=dict(dataset_id=i,start_node=offset,end_node=offset+n,num_nodes=n,num_features=d.num_node_features,num_classes=c,class_offset=co)
        edges.append(d.edge_index+offset)
        for key,v in zip(keys,[d.y,d.y+co,torch.full((n,),i),torch.arange(n),d.train_mask,d.val_mask,d.test_mask]): parts[key].append(v)
        offset+=n; co+=c
    g.update({k:torch.cat(v) for k,v in parts.items()}); g.update(edge_index=torch.cat(edges,1),num_nodes=offset,num_classes=co,global_node_id=torch.arange(offset))
    a,b=g['edge_index']; assert torch.equal(g['dataset_id'][a],g['dataset_id'][b]); torch.save(g,ROOT/'data/processed/combined_graph.pt'); return g

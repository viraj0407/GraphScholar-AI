import copy,time,random
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch_geometric.nn import GCNConv,SAGEConv,GATConv
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,precision_recall_fscore_support
import joblib
from src.data_pipeline import ART,normalize

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

def metrics(y,p,c):
    pr,re,f,_=precision_recall_fscore_support(y,p,labels=list(range(c)),average='macro',zero_division=0)
    return dict(accuracy=accuracy_score(y,p),precision=pr,recall=re,macro_f1=f)

class MLP(nn.Module):
    def __init__(self,f,c):
        super().__init__(); self.net=nn.Sequential(nn.Linear(f,64),nn.LayerNorm(64),nn.ReLU(),nn.Dropout(.5),nn.Linear(64,32),nn.ReLU(),nn.Dropout(.5),nn.Linear(32,c))
    def forward(self,x,e=None): return self.net(x)

class GNN(nn.Module):
    def __init__(self,f,c,kind):
        super().__init__(); conv={'gcn':GCNConv,'graphsage':SAGEConv,'gat':GATConv}[kind]; self.a=conv(f,32); self.b=conv(32,c); self.drop=nn.Dropout(.5)
    def forward(self,x,e): return self.b(self.drop(self.a(x,e).relu()),e)

class UnifiedGNN(nn.Module):
    def __init__(self,meta,kind):
        super().__init__(); self.names=sorted(meta,key=lambda k:meta[k]['start_node']); self.enc=nn.ModuleDict({k:nn.Sequential(nn.Linear(meta[k]['num_features'],64),nn.LayerNorm(64),nn.ReLU(),nn.Dropout(.5)) for k in self.names}); self.backbone=GNN(64,32,kind); self.head=nn.ModuleDict({k:nn.Linear(32,meta[k]['num_classes']) for k in self.names}); self.meta=meta
    def forward(self,x,e):
        z=self.backbone(torch.cat([self.enc[k](x[k]) for k in self.names]),e)
        return {k:self.head[k](z[self.meta[k]['start_node']:self.meta[k]['end_node']]) for k in self.names}

def fit_neural(model,forward,targets,epochs=100,patience=15):
    opt=torch.optim.Adam(model.parameters(),lr=.01,weight_decay=5e-4); best=-1; wait=0; history=[]; start=time.perf_counter()
    for ep in range(1,epochs+1):
        model.train(); opt.zero_grad(); out=forward(); loss=torch.stack([nn.functional.cross_entropy(out[k][t[1]],t[0][t[1]]) for k,t in targets.items()]).mean(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            out=forward(); score=np.mean([metrics(t[0][t[2]].cpu().numpy(),out[k][t[2]].argmax(1).cpu().numpy(),t[4])['macro_f1'] for k,t in targets.items()])
        history.append(dict(epoch=ep,train_loss=loss.item(),val_macro_f1=score))
        if score>best: best=score; state=copy.deepcopy(model.state_dict()); best_ep=ep; wait=0
        else: wait+=1
        if wait>=patience: break
    model.load_state_dict(state); model.eval(); return best_ep,time.perf_counter()-start,pd.DataFrame(history)

def run(data,graph=None,kinds=('logistic_regression','random_forest','mlp'),seed=42,device='cpu',epochs=100,evaluate_test=False):
    rows=[]; splits=[('validation',2)]+([('test',3)] if evaluate_test else [])
    def record(k,kind,t,p,elapsed,ep=None):
        for split,idx in splits:
            mask=t[idx].cpu().numpy(); rows.append(dict(dataset=k,model=kind,seed=seed,split=split,training_time_seconds=elapsed,best_epoch=ep,**metrics(t[0].cpu().numpy()[mask],p[mask],t[4])))
    def target(d): return (d.y.to(device),d.train_mask.to(device),d.val_mask.to(device),d.test_mask.to(device),int(d.y.max())+1)
    for kind in kinds:
        seed_all(seed)
        if kind.startswith('unified_'):
            assert graph is not None
            targets={k:target(d) for k,d in data.items()}; x={k:normalize(d.x).to(device) for k,d in data.items()}; e=graph['edge_index'].to(device); model=UnifiedGNN(graph['metadata'],kind[8:]).to(device); forward=lambda:model(x,e)
            ep,elapsed,h=fit_neural(model,forward,targets,epochs); h.to_csv(ART/f'metrics/{kind}_{seed}_history.csv',index=False)
            with torch.no_grad(): out=forward()
            for k,t in targets.items(): record(k,kind,t,out[k].argmax(1).cpu().numpy(),elapsed,ep)
            torch.save({'state_dict':model.cpu().state_dict(),'metadata':graph['metadata'],'kind':kind},ART/f'models/{kind}_{seed}.pt'); continue
        for k,d in data.items():
            seed_all(seed); t=target(d); x=normalize(d.x); c=t[4]; tag=f'{k}_{kind}_{seed}'
            if kind in ('logistic_regression','random_forest'):
                model=LogisticRegression(C=10,max_iter=1000,random_state=seed) if kind=='logistic_regression' else RandomForestClassifier(n_estimators=200,n_jobs=2,random_state=seed)
                a=x.numpy(); mask=d.train_mask.numpy(); start=time.perf_counter(); model.fit(a[mask],d.y.numpy()[mask]); elapsed=time.perf_counter()-start; record(k,kind,t,model.predict(a),elapsed); joblib.dump(model,ART/f'models/{tag}.joblib')
            else:
                x=x.to(device); e=d.edge_index.to(device); model=(MLP(x.shape[1],c) if kind=='mlp' else GNN(x.shape[1],c,kind)).to(device); forward=lambda:{k:model(x,e)}
                ep,elapsed,h=fit_neural(model,forward,{k:t},epochs); h.to_csv(ART/f'metrics/{tag}_history.csv',index=False)
                with torch.no_grad(): p=forward()[k].argmax(1).cpu().numpy()
                record(k,kind,t,p,elapsed,ep); torch.save({'state_dict':model.cpu().state_dict(),'input_dim':x.shape[1],'num_classes':c,'kind':kind},ART/f'models/{tag}.pt')
            print(k,kind,'complete',flush=True)
    return pd.DataFrame(rows)

def export_gnn_onnx(
    model,
    x,
    edge_index,
    output_path
):

    import onnx

    model = model.cpu().eval()

    x = x.detach().cpu().float()

    edge_index = (
        edge_index.detach().cpu().long()
    )

    with torch.no_grad():

        torch.onnx.export(

            model,

            (x, edge_index),

            str(output_path),

            input_names=[
                "node_features",
                "edge_indices"
            ],

            output_names=["logits"],

            dynamic_axes={
                "node_features": {
                    0: "num_nodes"
                },
                "edge_indices": {
                    1: "num_edges"
                },
                "logits": {
                    0: "num_nodes"
                }
            },

            opset_version=18,

            dynamo=False

        )

    onnx_model = onnx.load(
        str(output_path)
    )

    onnx.checker.check_model(onnx_model)

    print("ONNX structural validation passed.")
    print("Exported:", output_path)

    return output_path
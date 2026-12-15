import json
from pathlib import Path
import numpy as np
import torch
import onnxruntime as ort
from torch_geometric.utils import subgraph
from src.model_pipeline import GNN
from api.inference import DATASETS, normalize_features

def main():
    torch.set_num_threads(2); rows=[]
    for name,cfg in DATASETS.items():
        kind=cfg['architecture'].lower(); root=Path('artifacts')
        ck=torch.load(root/'models'/f'{name}_{kind}_42.pt',map_location='cpu',weights_only=True)
        model=GNN(ck['input_dim'],ck['num_classes'],kind); model.load_state_dict(ck['state_dict']); model.eval()
        with np.load(root/'inference_data'/f'{name}.npz',allow_pickle=False) as d:
            x=torch.from_numpy(normalize_features(d['node_features'])); e=torch.from_numpy(d['edge_indices'].astype(np.int64))
        opts=ort.SessionOptions(); opts.intra_op_num_threads=2; opts.inter_op_num_threads=1
        session=ort.InferenceSession(str(root/'onnx'/cfg['model']),sess_options=opts,providers=['CPUExecutionProvider'])
        for n in [len(x),1,10,50,100,500]:
            xx=x[:n]; ee=e if n==len(x) else subgraph(torch.arange(n),e,relabel_nodes=True,num_nodes=len(x))[0]
            with torch.no_grad(): a=model(xx,ee).numpy()
            b=session.run(['logits'],{'node_features':xx.numpy(),'edge_indices':ee.numpy()})[0]
            assert a.shape==b.shape and np.isfinite(b).all()
            agreement=float(np.mean(a.argmax(1)==b.argmax(1))); close=bool(np.allclose(a,b,atol=1e-4,rtol=1e-3))
            rows.append(dict(dataset=name,nodes=n,max_error=float(np.max(np.abs(a-b))),agreement=agreement,passed=close and agreement>=.999))
            print(rows[-1])
    out=Path('artifacts/metrics/onnx_release_verification.json'); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(rows,indent=2))
    if not all(r['passed'] for r in rows): raise SystemExit('ONNX equivalence failed')
if __name__=='__main__': main()

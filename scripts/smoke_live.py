import sys, requests
base=sys.argv[1].rstrip('/')
for path in ['/','/ready','/datasets','/static/script.js']:
    r=requests.get(base+path,timeout=90); r.raise_for_status(); print(path,r.status_code)
for name in ['cora','citeseer','pubmed']:
    r=requests.post(base+'/predict/dataset_node',json={'dataset':name,'node_id':100},timeout=90); r.raise_for_status(); assert r.json()['dataset']==name
    r=requests.get(base+'/graph/neighborhood',params={'dataset':name,'node_id':100,'hops':2,'limit':50},timeout=90); r.raise_for_status(); assert r.json()['center']==100
    print(name,'PASS')

from fastapi import FastAPI
from fastapi.testclient import TestClient
from api.security import ReleaseSecurity

def client(**kw):
    app=FastAPI()
    @app.post('/predict')
    async def predict(body:dict): return body
    @app.get('/datasets')
    def datasets(): return []
    app.add_middleware(ReleaseSecurity,**kw)
    return TestClient(app)

def test_headers():
    assert client().get('/datasets').headers['x-frame-options']=='DENY'
def test_body_limit():
    assert client(max_body=20).post('/predict',json={'x':'a'*30}).status_code==413
def test_stream_limit():
    assert client(max_body=20).post('/predict',content=iter([b'a'*15,b'b'*15]),headers={'content-type':'application/json'}).status_code==413
def test_content_type():
    assert client().post('/predict',content='abc').status_code==415
def test_rate_limit():
    with client(general=2) as c:
        assert c.get('/datasets').status_code==200
        assert c.get('/datasets').status_code==200
        assert c.get('/datasets').status_code==429
def test_valid_json():
    assert client().post('/predict',json={'x':1}).json()=={'x':1}

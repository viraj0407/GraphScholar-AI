import asyncio, time
from contextlib import nullcontext
from collections import OrderedDict
from starlette.responses import JSONResponse

class ReleaseSecurity:
    def __init__(self, app, max_body=32*1024*1024, general=120, custom=10):
        self.app=app; self.max_body=max_body; self.general=general; self.custom=custom
        self.clients=OrderedDict(); self.slots=asyncio.Semaphore(1)
    async def __call__(self, scope, receive, send):
        if scope['type']!='http': return await self.app(scope,receive,send)
        path=scope['path']; method=scope['method']; headers=dict(scope['headers'])
        async def secure_send(message):
            if message['type']=='http.response.start':
                message['headers']=list(message.get('headers',[]))+[(b'x-content-type-options',b'nosniff'),(b'x-frame-options',b'DENY'),(b'referrer-policy',b'no-referrer'),(b'permissions-policy',b'camera=(), microphone=(), geolocation=()')]
            await send(message)
        async def reject(status, detail):
            await JSONResponse({'detail':detail},status_code=status,headers={'Retry-After':'60'} if status==429 else {})(scope,receive,secure_send)
        if path not in ('/health','/ready') and not path.startswith('/static/'):
            ip=(scope.get('client') or ('unknown',0))[0]; now=time.monotonic(); key=(ip,path=='/predict')
            start,count=self.clients.get(key,(now,0))
            if now-start>=60: start,count=now,0
            limit=self.custom if path=='/predict' else self.general
            if count>=limit: return await reject(429,'Rate limit exceeded')
            self.clients[key]=(start,count+1); self.clients.move_to_end(key)
            if len(self.clients)>4096: self.clients.popitem(last=False)
        if method in ('POST','PUT','PATCH'):
            try: length=int(headers.get(b'content-length',b'0'))
            except ValueError: return await reject(400,'Invalid content length')
            if length<0: return await reject(400,'Invalid content length')
            limit_bytes=self.max_body if path=='/predict' else min(self.max_body, 512*1024)
            if length>limit_bytes: return await reject(413,'Request too large')
            if headers.get(b'content-encoding',b'identity')!=b'identity': return await reject(415,'Unsupported content encoding')
            if headers.get(b'content-type',b'').split(b';')[0].strip()!=b'application/json': return await reject(415,'JSON required')
            if path=='/predict' and self.slots.locked(): return await reject(503,'Server busy; retry shortly')
            async with (self.slots if path=='/predict' else nullcontext()):
                body=bytearray()
                try:
                    async with asyncio.timeout(30):
                        while True:
                            msg=await receive()
                            if msg['type']=='http.disconnect': return
                            body.extend(msg.get('body',b''))
                            if len(body)>limit_bytes: return await reject(413,'Request too large')
                            if not msg.get('more_body',False): break
                except TimeoutError: return await reject(408,'Request timeout')
                sent=False
                async def replay():
                    nonlocal sent
                    if not sent:
                        sent=True; return {'type':'http.request','body':bytes(body),'more_body':False}
                    return await receive()
                return await self.app(scope,replay,secure_send)
        return await self.app(scope,receive,secure_send)

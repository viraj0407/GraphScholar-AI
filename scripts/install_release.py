from pathlib import Path
import shutil
p=Path('api/main.py'); s=p.read_text(encoding='utf-8')
marker='# GraphScholar release middleware'
if marker not in s:
    shutil.copy2(p,p.with_suffix('.py.pre-release'))
    s+='\n'+marker+'''\nfrom api.security import ReleaseSecurity\nfrom fastapi.responses import JSONResponse\napp.add_middleware(ReleaseSecurity)\n\n@app.get("/ready", include_in_schema=False)\ndef readiness():\n    state = health()\n    return JSONResponse(state, status_code=200 if state["status"] == "healthy" else 503)\n'''
    compile(s,str(p),'exec'); p.write_text(s,encoding='utf-8')
print('Release middleware installed')

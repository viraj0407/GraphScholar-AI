$ErrorActionPreference = 'Stop'
function Check { if ($LASTEXITCODE -ne 0) { throw "Release step failed: $LASTEXITCODE" } }
python scripts/install_release.py; Check
python -m pip install -r requirements-api.txt pytest pytest-cov httpx requests; Check
python -m pytest tests/test_system.py tests/test_release_security.py --cov=api --cov-report=term-missing --cov-fail-under=85; Check
python -m scripts.verify_onnx; Check
docker build -t graphscholar-ai .; Check
docker run --rm -d --name graphscholar-release -p 8010:8000 graphscholar-ai; Check
try {
  Start-Sleep -Seconds 10
  python scripts/smoke_live.py http://127.0.0.1:8010; Check
} finally { docker stop graphscholar-release }
Write-Host 'Local release gates passed. Review git status and publish artifacts before deploying.'

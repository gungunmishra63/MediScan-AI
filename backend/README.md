# Backend

FastAPI service for request validation, model inference orchestration, agent workflow orchestration, and persistence.

The API implementation will follow after the ML input/output contract is defined. Enforce upload size and content validation. Do not log image contents or secrets.

With the repository virtual environment activated:
```powershell
pip install -r requirements.txt
```

First implementation target: `GET /health`, followed by a typed analysis request/response contract.

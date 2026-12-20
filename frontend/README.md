# Frontend — React + Vite

A responsive research dashboard for selecting a chest X-ray and viewing the backend's structured model response and Grad-CAM attribution overlay when a trained checkpoint is available. The interface never fabricates scores; it displays the backend's explicit error when the trained checkpoint is unavailable.

## Run
```bash
npm install
npm run dev
```

Set `VITE_API_BASE_URL` to the FastAPI origin (default `http://127.0.0.1:8000`). The frontend accepts JPEG/PNG up to 10 MB and posts the file to `POST /api/v1/analyses`.

Build check: `npm run build`.

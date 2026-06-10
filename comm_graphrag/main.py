from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from comm_graphrag.api import documents, evaluation, graph, qa
from comm_graphrag.core.config import get_settings

settings = get_settings()
app = FastAPI(title=settings.app_name, version="0.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(documents.router)
app.include_router(qa.router)
app.include_router(graph.router)
app.include_router(evaluation.router)
app.mount("/", StaticFiles(directory="comm_graphrag/static", html=True), name="static")


@app.get("/health")
def health():
    return {"status": "ok", "app": settings.app_name, "version": "0.2.0"}

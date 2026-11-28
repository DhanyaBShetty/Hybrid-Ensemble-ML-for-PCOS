from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pipeline1_api import router as pipeline1_router

app = FastAPI(
    title="PCOS Classical Pipeline API",
    description="Pipeline 1 - Classical feature extraction and dynamic ensemble selection",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "https://hybrid-ensemble-ml-for-pcos.vercel.app/"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(pipeline1_router)

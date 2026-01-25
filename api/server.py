from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Any, Dict
import torch

class QueryRequest(BaseModel):
    query: str

class PredictionReason(BaseModel):
    step: str
    detail: str

class PredictionResponse(BaseModel):
    query: str
    predictions: List[Any]
    reasoning: List[PredictionReason]

def create_app(inference_engine, emb_engine):
    app = FastAPI(title="Ripple Effect Analysis API", version="1.0")

    @app.post("/predict", response_model=PredictionResponse)
    async def predict(request: QueryRequest):
        # 1. Embed query
        encoded = emb_engine.tokenizer(request.query, return_tensors='pt', padding=True).to(emb_engine.device)
        with torch.no_grad():
            q_emb = emb_engine.semantic_model(**encoded).last_hidden_state[:, 0, :].cpu().squeeze(0)
        
        # 2. Get predictions
        results = inference_engine.predict(request.query, q_emb)
        
        candidates = [{"id": r[0], "score": float(r[1])} for r in results]
        
        # 3. Build reasoning
        if not candidates:
            reasoning = [{"step": "Inference", "detail": "No functions met the threshold."}]
        else:
            reasoning = [
                {"step": "Interpretation", "detail": f"Query processed: {request.query}"},
                {"step": "Top Match", "detail": f"Function '{candidates[0]['id']}' identified as primary impact node."}
            ]
            
        return PredictionResponse(
            query=request.query,
            predictions=candidates,
            reasoning=[PredictionReason(**r) for r in reasoning]
        )

    return app

"""FastAPI wrapper for fraud_library - ready for Aliyun ECS deployment."""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
import json
from fraud_library.match_pipeline import run_match

app = FastAPI(
    title="Fraud Pattern Library API",
    description="SMS fraud detection using pattern matching",
    version="1.0.0"
)

class AnalyzeRequest(BaseModel):
    text: str
    model_signals: Optional[dict] = None
    metadata: Optional[dict] = None

class AnalyzeResponse(BaseModel):
    result: dict
    status: str

@app.get("/health")
async def health_check():
    """Health check endpoint for Aliyun ECS."""
    return {"status": "healthy", "service": "fraud-library"}

@app.post("/analyze")
async def analyze_message(request: AnalyzeRequest):
    """Analyze SMS for fraud patterns."""
    try:
        if not request.text or not request.text.strip():
            raise HTTPException(status_code=400, detail="Text cannot be empty")
        
        result = run_match(
            request.text,
            model_signals=request.model_signals,
            metadata=request.metadata,
            config_path=None,
            patterns_path=None,
            corpus_path=None,
            use_corpus=True,
            include_evidence=True,
        )
        
        # Remove pre-computed risk/decision - let LLM decide
        cleaned_result = {
            "library_version": result.get("library_version"),
            "ontology_fingerprint": result.get("ontology_fingerprint"),
            "matched_patterns": result.get("matched_patterns", []),
            "evidence_atoms": result.get("evidence_atoms", []),
            "dataset_anchors": result.get("dataset_anchors", {}),
        }
        
        return {
            "result": cleaned_result,
            "status": "success"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
async def root():
    """API info endpoint."""
    return {
        "service": "Fraud Pattern Library API",
        "endpoints": {
            "health": "/health",
            "analyze": "/analyze (POST)",
            "docs": "/docs"
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

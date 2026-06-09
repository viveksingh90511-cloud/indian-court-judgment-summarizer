from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional, Dict, Any, List
import json

from app.db import init_db, save_judgment, get_all_judgments, get_judgment_by_id, delete_judgment, search_judgments
from app.utils import extract_text_from_pdf, clean_text, extract_case_title
from app.summarizer import summarize_judgment
from app.ner import extract_all_entities

app = FastAPI(
    title="Indian Court Judgment Summarizer API",
    description="Backend services for summarizing judgments and extracting legal entities",
    version="1.0.0"
)

# Enable CORS for frontend integrations
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Open for development
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize database schema on startup
@app.on_event("startup")
def startup_event():
    init_db()

@app.get("/api/health")
def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": "Indian Court Judgment Summarizer"}

@app.post("/api/summarize")
async def summarize(
    file: Optional[UploadFile] = File(None),
    text: Optional[str] = Form(None),
    case_title: Optional[str] = Form(None),
    summary_type: str = Form("hybrid")
):
    """
    Summarizes a legal judgment document.
    Accepts either an uploaded file (PDF/TXT) or raw text passed in the request body.
    """
    # 1. Extract raw text from input
    raw_text = ""
    if file:
        file_bytes = await file.read()
        filename = file.filename.lower()
        if filename.endswith(".pdf"):
            try:
                raw_text = extract_text_from_pdf(file_bytes)
            except Exception as e:
                raise HTTPException(status_code=400, detail=f"Failed to parse PDF document: {str(e)}")
        elif filename.endswith(".txt"):
            try:
                raw_text = clean_text(file_bytes.decode("utf-8", errors="ignore"))
            except Exception as e:
                raise HTTPException(status_code=400, detail=f"Failed to parse text document: {str(e)}")
        else:
            raise HTTPException(status_code=400, detail="Unsupported file format. Please upload a .pdf or .txt file.")
    elif text:
        raw_text = clean_text(text)
    else:
        raise HTTPException(status_code=400, detail="No source material provided. Please upload a file or submit raw text.")

    if not raw_text or len(raw_text.strip()) < 100:
        raise HTTPException(status_code=400, detail="Document text is too short. Please provide a substantive judgment text.")

    # 2. Extract or guess case title
    title = case_title or (file.filename if file else "")
    if not title or title.endswith((".pdf", ".txt")):
        title = extract_case_title(raw_text)

    # 3. Generate summary
    try:
        summary = summarize_judgment(raw_text, summary_type=summary_type)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Summarization pipeline failure: {str(e)}")

    # 4. Extract legal entities
    try:
        entities = extract_all_entities(raw_text, case_title=title)
    except Exception as e:
        # Fallback to empty entities structure rather than failing the whole request
        print(f"NER Extraction error: {e}")
        entities = {"sections": [], "citations": [], "judges": [], "parties": [], "verdicts": []}

    # 5. Save to local SQLite database
    try:
        judgment_id = save_judgment(title, raw_text, summary, entities)
    except Exception as e:
        print(f"Failed to save record to DB: {e}")
        judgment_id = -1

    return {
        "id": judgment_id,
        "case_title": title,
        "summary": summary,
        "entities": entities
    }

@app.get("/api/cases", response_model=List[Dict[str, Any]])
def list_cases():
    """Retrieves all summarized cases in the database."""
    try:
        return get_all_judgments()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database query failure: {str(e)}")

@app.get("/api/cases/{case_id}")
def get_case(case_id: int):
    """Retrieves detailed case text and summary by ID."""
    try:
        case = get_judgment_by_id(case_id)
        if not case:
            raise HTTPException(status_code=404, detail="Case not found.")
        return case
    except Exception as e:
        if isinstance(e, HTTPException):
            raise e
        raise HTTPException(status_code=500, detail=f"Database query failure: {str(e)}")

@app.delete("/api/cases/{case_id}")
def delete_case(case_id: int):
    """Deletes a case from the database."""
    try:
        success = delete_judgment(case_id)
        if not success:
            raise HTTPException(status_code=404, detail="Case not found or could not be deleted.")
        return {"status": "success", "message": f"Case {case_id} deleted."}
    except Exception as e:
        if isinstance(e, HTTPException):
            raise e
        raise HTTPException(status_code=500, detail=f"Database operation failure: {str(e)}")

@app.get("/api/search")
def search_cases(q: str = Query(..., min_length=1)):
    """Searches case titles, text, and entities in the database."""
    try:
        return search_judgments(q)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")

import re
import io
from typing import Tuple
from pypdf import PdfReader

def clean_text(text: str) -> str:
    """
    Cleans raw judgment text by:
    - Normalizing whitespace (replacing multiple tabs/spaces/newlines)
    - Removing boilerplate headers and footer noise (e.g., page numbers, 'Digitally signed by...')
    - Preserving sentence-level casing for NER and final summary.
    """
    if not text:
        return ""
    
    # Remove digital signature boilerplate common in Indian SC judgments
    text = re.sub(r"Digitally signed by.*?\n", "", text, flags=re.IGNORECASE)
    text = re.sub(r"Signature Not Verified.*?\n", "", text, flags=re.IGNORECASE)
    
    # Remove page numbering lines e.g. "Page 1 of 25", "Page | 5", "[1]"
    text = re.sub(r"\bPage\s+\d+\s+of\s+\d+\b", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\bPage\s*\|\s*\d+\b", "", text, flags=re.IGNORECASE)
    
    # Normalize multiple line breaks and spacing
    text = re.sub(r'\r\n', '\n', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'[ \t]+', ' ', text)
    
    # Clean leading/trailing whitespaces on each line
    lines = [line.strip() for line in text.split('\n')]
    text = '\n'.join(line for line in lines if line)
    
    return text.strip()

def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    """
    Extracts text from PDF bytes using PyPDF.
    """
    pdf_file = io.BytesIO(pdf_bytes)
    reader = PdfReader(pdf_file)
    extracted_text = []
    
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            extracted_text.append(page_text)
            
    raw_text = "\n".join(extracted_text)
    return clean_text(raw_text)

def extract_case_title(text: str) -> str:
    """
    Heuristically extracts the case title from the top portion of the judgment text.
    Looks for pattern like: [Petitioner] Versus/Vs. [Respondent]
    Defaults to 'Unnamed Court Judgment' if no pattern is found.
    """
    if not text:
        return "Unnamed Court Judgment"
        
    # Look at the first 1500 characters where the header and parties are usually mentioned
    header = text[:1500]
    lines = [line.strip() for line in header.split('\n') if line.strip()]
    
    # 1. Search for a line that contains ONLY the versus separator
    versus_keywords = {"versus", "vs.", "v.", "vs", "v"}
    for i, line in enumerate(lines):
        if line.lower() in versus_keywords:
            if i > 0 and i < len(lines) - 1:
                petitioner = lines[i-1]
                respondent = lines[i+1]
                return f"{petitioner} vs. {respondent}"
                
    # 2. Search for inline versus pattern within individual lines
    versus_patterns = [
        r"(.+?)\s+versus\s+(.+)",
        r"(.+?)\s+vs\.\s+(.+)",
        r"(.+?)\s+v\.\s+(.+)",
        r"(.+?)\s+vs\s+(.+)",
    ]
    for line in lines:
        for pattern in versus_patterns:
            match = re.search(pattern, line, re.IGNORECASE)
            if match:
                petitioner = match.group(1).strip()
                respondent = match.group(2).strip()
                return f"{petitioner} vs. {respondent}"
                
    # Fallback to first non-boilerplate line
    if lines:
        candidate = lines[0]
        # Ignore common court names in headers
        if "IN THE" in candidate.upper() or "COURT OF" in candidate.upper() or "SUPREME" in candidate.upper():
            if len(lines) > 1:
                candidate = lines[1]
        if len(candidate) > 80:
            return candidate[:80] + "..."
        return candidate
        
    return "Unnamed Court Judgment"

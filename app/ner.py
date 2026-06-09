import re
import spacy
from typing import Dict, List, Set

def load_nlp_model():
    """
    Attempts to load the standard spaCy English model.
    Downloads it programmatically if missing, falling back to blank model on failure.
    """
    try:
        return spacy.load("en_core_web_sm")
    except OSError:
        try:
            # Try installing en_core_web_sm programmatically
            from spacy.cli import download
            download("en_core_web_sm")
            return spacy.load("en_core_web_sm")
        except Exception:
            # Fallback to blank model so the application never crashes
            return spacy.blank("en")

# Initialize NLP model
nlp = load_nlp_model()

def clean_extracted_items(items: List[str]) -> List[str]:
    """Removes duplicates, trims whitespace, and sorts the list."""
    seen = set()
    cleaned = []
    for item in items:
        # Normalize spaces
        norm = re.sub(r'\s+', ' ', item.strip())
        if norm and norm.lower() not in seen:
            seen.add(norm.lower())
            cleaned.append(norm)
    return sorted(cleaned)

def extract_sections(text: str) -> List[str]:
    """Extracts IPC, CrPC, and Constitutional sections and articles."""
    # Matches patterns like: Section 302 IPC, Sec. 482 of CrPC, Article 21 of the Constitution
    pattern = r"\b(?:Section|Sec\.|Article|Art\.)\s+\d+[A-Za-z]?(?:\s+(?:of|read\s+with|read\s+together\s+with)\s+(?:the\s+)?(?:IPC|Indian\s+Penal\s+Code|Cr\.?P\.?C\.?|Code\s+of\s+Criminal\s+Procedure|Constitution(?:\s+of\s+India)?|CPC|Code\s+of\s+Civil\s+Procedure|Evidence\s+Act))?\b"
    matches = re.findall(pattern, text, re.IGNORECASE)
    
    # Also extract short sections e.g., "Section 302" if accompanied by keywords elsewhere,
    # but here we focus on explicit patterns to maintain high precision
    return clean_extracted_items(matches)

def extract_citations(text: str) -> List[str]:
    """Extracts Indian law citations like AIR, SCC, SCR, and SCC Online."""
    patterns = [
        r"\bAIR\s*\d{4}\s*SC\s*\d+\b",                           # AIR 2021 SC 123
        r"\b\d{4}\s*\(\d+\)\s*SCC\s*\d+\b",                       # 2020 (1) SCC 456
        r"\b\d{4}\s*SCC\s*OnLine\s*[A-Z\s]+\s*\d+\b",             # 2021 SCC OnLine SC 456
        r"\b\d{4}\s*\d+\s*SCR\s*\d+\b",                           # 2019 3 SCR 12
        r"\b\d{4}\s*\(\d+\)\s*SCALE\s*\d+\b",                     # 2018 (2) SCALE 890
        r"\b\d{4}\s*\(\d+\)\s*JT\s*\d+\b",                        # 2017 (3) JT 112
    ]
    
    citations = []
    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        citations.extend(matches)
        
    return clean_extracted_items(citations)

def extract_judges(text: str) -> List[str]:
    """Extracts judge names using honorifics and title patterns."""
    # Matches patterns like: Justice Chandrachud, Hon'ble Mr. Justice Lalit, Justice D.Y. Chandrachud
    pattern = r"(?:Hon'ble\s+)?(?:Mr\.|Mrs\.|Ms\.)?\s*Justice\s+((?:[A-Z]\.?\s*)*[A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)*)"
    matches = re.findall(pattern, text)
    
    # We want to keep the full title "Justice Name"
    judges = [f"Justice {name}" for name in matches if name.lower() not in ['court', 'of', 'and', 'the']]
    return clean_extracted_items(judges)

def extract_parties(text: str, case_title: str = "") -> List[str]:
    """Extracts petitioner and respondent parties."""
    parties = []
    
    # If case title is available, parse parties from it first
    if case_title and " vs. " in case_title:
        title_parties = case_title.split(" vs. ")
        parties.extend(title_parties)
    elif case_title and " v. " in case_title:
        title_parties = case_title.split(" v. ")
        parties.extend(title_parties)
        
    # Also find party patterns in the text e.g., "State of Maharashtra", "Union of India"
    common_parties = r"\b(?:State\s+of\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?|Union\s+of\s+India|Central\s+Bureau\s+of\s+Investigation|C\.?B\.?I\.?)\b"
    matches = re.findall(common_parties, text)
    parties.extend(matches)
    
    # Clean up and filter standard words
    return clean_extracted_items(parties)

def extract_verdict(text: str) -> List[str]:
    """Extracts verdict outcome phrases and final judicial directions."""
    outcome_keywords = [
        r"appeal\s+(?:is\s+)?(?:allowed|dismissed|allowed\s+in\s+part)",
        r"accused\s+(?:is\s+)?(?:acquitted|convicted)",
        r"bail\s+(?:is\s+)?(?:granted|rejected|refused|allowed)",
        r"conviction\s+(?:is\s+)?(?:upheld|set\s+aside)",
        r"petition\s+(?:is\s+)?(?:allowed|dismissed|rejected)",
        r"sentence\s+is\s+suspended",
        r"judgment\s+is\s+reversed",
    ]
    
    verdicts = []
    for pattern in outcome_keywords:
        matches = re.findall(pattern, text, re.IGNORECASE)
        verdicts.extend(matches)
        
    # Summarize to concise outcomes
    outcomes = []
    for verdict in verdicts:
        v_lower = verdict.lower()
        if "appeal" in v_lower and "allowed" in v_lower:
            outcomes.append("Appeal Allowed")
        elif "appeal" in v_lower and "dismissed" in v_lower:
            outcomes.append("Appeal Dismissed")
        elif "acquitted" in v_lower:
            outcomes.append("Accused Acquitted")
        elif "convicted" in v_lower:
            outcomes.append("Accused Convicted")
        elif "bail" in v_lower and "granted" in v_lower:
            outcomes.append("Bail Granted")
        elif "bail" in v_lower and ("rejected" in v_lower or "refused" in v_lower):
            outcomes.append("Bail Rejected")
        elif "conviction" in v_lower and "upheld" in v_lower:
            outcomes.append("Conviction Upheld")
        elif "conviction" in v_lower and "set aside" in v_lower:
            outcomes.append("Conviction Set Aside")
        elif "petition" in v_lower and "dismissed" in v_lower:
            outcomes.append("Petition Dismissed")
        else:
            outcomes.append(verdict.title())
            
    return clean_extracted_items(outcomes)

def extract_all_entities(text: str, case_title: str = "") -> Dict[str, List[str]]:
    """Extracts all legal entities and returns a structured dictionary."""
    return {
        "sections": extract_sections(text),
        "citations": extract_citations(text),
        "judges": extract_judges(text),
        "parties": extract_parties(text, case_title),
        "verdicts": extract_verdict(text)
    }

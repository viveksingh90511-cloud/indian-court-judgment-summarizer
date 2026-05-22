import re
import numpy as np
from typing import List, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer

# Lazy-loaded transformer pipeline
summarizer_pipeline = None

def get_summarizer():
    """Lazily initializes and returns the Hugging Face summarization pipeline."""
    global summarizer_pipeline
    if summarizer_pipeline is None:
        try:
            from transformers import pipeline
            # Using a lightweight, high-performance model suitable for standard CPUs
            summarizer_pipeline = pipeline(
                "summarization", 
                model="sshleifer/distilbart-cnn-12-6", 
                device=-1  # Force CPU execution
            )
        except Exception as e:
            print(f"Warning: Failed to load transformer model. Fallback to extractive summary. Details: {e}")
            summarizer_pipeline = False
    return summarizer_pipeline

def split_sentences(text: str) -> List[str]:
    """Splits text into sentences while respecting common legal abbreviations."""
    # List of common abbreviations to prevent incorrect sentence splits
    abbrev_list = {
        "justice", "mr", "mrs", "ms", "vs", "v", "sec", "art", "no", "co", "ltd", 
        "inc", "air", "scc", "scr", "hon'ble", "ors", "anr", "pvt", "u.p", "m.p", 
        "s.c", "appellant", "respondent", "petitioner", "i.e", "e.g", "etc"
    }
    
    # Split by dot followed by space and uppercase letter, digit, or brackets/quotes
    raw_splits = re.split(r'\.(?=\s+[A-Z\d\(\"\'\[])', text)
    
    sentences = []
    current_sentence = []
    
    for part in raw_splits:
        if not part:
            continue
        current_sentence.append(part)
        
        # Check if the part ends with an abbreviation
        part_strip = part.strip()
        words = re.findall(r'\b[a-zA-Z\.\']+\b', part_strip)
        if words:
            last_word = words[-1]
            last_word_lower = last_word.lower()
            # If it's an abbreviation, merge it with the next chunk
            if (last_word_lower in abbrev_list or 
                (len(last_word) == 1 and last_word.isupper()) or
                (len(last_word) == 2 and last_word.endswith('.'))):
                continue
                
        # No abbreviation detected, finalize this sentence
        sentences.append(".".join(current_sentence).strip() + ".")
        current_sentence = []
        
    if current_sentence:
        sentences.append(".".join(current_sentence).strip() + ".")
        
    # Clean up newlines and excessive spacing
    cleaned_sentences = []
    for s in sentences:
        clean_s = s.replace("\n", " ")
        clean_s = re.sub(r'\s+', ' ', clean_s).strip()
        # Remove trailing double dots if any
        clean_s = re.sub(r'\.\.$', '.', clean_s)
        if len(clean_s) > 15:
            cleaned_sentences.append(clean_s)
            
    return cleaned_sentences

def extract_tfidf_summary(text: str, target_sentence_count: int = 15) -> str:
    """
    Ranks sentences using TF-IDF sentence token importance.
    Returns the top sentences ordered by their original occurrence.
    """
    sentences = split_sentences(text)
    if len(sentences) <= target_sentence_count:
        return text

    # Extract sentence features using TF-IDF
    vectorizer = TfidfVectorizer(stop_words='english')
    try:
        tfidf_matrix = vectorizer.fit_transform(sentences)
    except ValueError:
        # If text is too sparse or empty, return original text
        return "\n".join(sentences[:target_sentence_count])

    # Score sentences by taking mean of non-zero TF-IDF token weights
    sentence_scores = []
    for idx in range(len(sentences)):
        row = tfidf_matrix.getrow(idx)
        if row.nnz > 0:
            sentence_scores.append(row.data.mean())
        else:
            sentence_scores.append(0.0)

    # Find indices of top N scoring sentences
    top_indices = np.argsort(sentence_scores)[-target_sentence_count:]
    # Sort indices chronologically to preserve text flow
    chronological_indices = sorted(top_indices)

    extractive_sentences = [sentences[idx] for idx in chronological_indices]
    return ". ".join(extractive_sentences) + "."

def run_abstractive_summary(text: str, max_length: int = 130, min_length: int = 30) -> str:
    """
    Passes text through a Hugging Face abstractive summarizer.
    """
    pipeline = get_summarizer()
    if not pipeline:
        return text  # Fallback to extractive output

    # Input length constraint check
    word_count = len(text.split())
    if word_count < 40:
        return text

    try:
        # Adjust lengths based on input size
        max_len = min(max_length, int(word_count * 0.8))
        min_len = min(min_length, int(max_len * 0.5))
        
        # Keep maximum lengths safe
        if max_len <= min_len:
            max_len = min_len + 10

        summary_result = pipeline(
            text, 
            max_length=max_len, 
            min_length=min_len, 
            do_sample=False
        )
        return summary_result[0]['summary_text']
    except Exception as e:
        print(f"Error during abstractive summarization: {e}")
        return text

def summarize_judgment(text: str, summary_type: str = "hybrid") -> str:
    """
    Main summarization entry point.
    - 'extractive': Returns TF-IDF ranked sentences.
    - 'abstractive': Directly runs abstractive summarization (truncated to first 1000 words).
    - 'hybrid': Extractive pre-filter, followed by abstractive summarization over the condensed base.
    """
    if not text or len(text.strip()) == 0:
        return "No text provided for summarization."

    if summary_type == "extractive":
        return extract_tfidf_summary(text, target_sentence_count=15)

    elif summary_type == "abstractive":
        # Truncate raw text to fit transformer token budget (~800 words)
        words = text.split()
        truncated_text = " ".join(words[:800])
        return run_abstractive_summary(truncated_text)

    else:  # hybrid
        # 1. Extractive stage (compress 30+ pages into 15-20 core sentences, ~400-500 words)
        extractive_base = extract_tfidf_summary(text, target_sentence_count=18)
        # 2. Abstractive stage (generate polished, human-like plain language paragraphs)
        return run_abstractive_summary(extractive_base, max_length=200, min_length=85)

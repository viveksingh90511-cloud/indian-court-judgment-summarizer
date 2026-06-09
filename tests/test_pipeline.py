import os
import sys
import unittest
import json
import sqlite3

# Add parent directory to path to import app modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.utils import clean_text, extract_case_title
from app.db import init_db, save_judgment, get_all_judgments, get_judgment_by_id, delete_judgment, search_judgments, DB_PATH
from app.ner import extract_all_entities, extract_sections, extract_citations, extract_judges, extract_verdict
from app.summarizer import split_sentences, extract_tfidf_summary, summarize_judgment

class TestJudgmentSummarizer(unittest.TestCase):
    
    @classmethod
    def setUpClass(cls):
        # Override the database to use an in-memory/test database if desired, 
        # but for testing we can initialize the schema on the default path,
        # run tests, and clean up test records, or let init_db handle it.
        init_db()

    def test_text_cleaning(self):
        dirty_text = "IN THE SUPREME COURT OF INDIA\n\nDigitally signed by XYZ\nDate: 2026.05.22\n\nPage 1 of 25\n\nThis is a   sentence. \tAnother sentence."
        cleaned = clean_text(dirty_text)
        
        self.assertNotIn("Digitally signed", cleaned)
        self.assertNotIn("Page 1 of 25", cleaned)
        self.assertIn("This is a sentence.", cleaned)
        self.assertIn("Another sentence.", cleaned)

    def test_case_title_extraction(self):
        case_text = "Criminal Appeal No. 100 of 2026\n\nState of Maharashtra \nVersus\nABC Appellant(s)\n\nJUDGMENT\nSection 302 of the IPC was invoked..."
        title = extract_case_title(case_text)
        self.assertEqual(title, "State of Maharashtra vs. ABC Appellant(s)")
        
        # Test fallback
        fallback_text = "IN THE SUPREME COURT\nSome Random Judgement Text"
        title_fallback = extract_case_title(fallback_text)
        self.assertEqual(title_fallback, "Some Random Judgement Text")

    def test_spacy_ner_extraction(self):
        sample_text = (
            "This judgment was delivered by Justice D.Y. Chandrachud. "
            "The petitioner was charged under Section 302 of the Indian Penal Code "
            "and Article 21 of the Constitution was invoked. "
            "We rely on the precedent AIR 2021 SC 123 and 2020 (1) SCC 456. "
            "Accordingly, the appeal is allowed and the conviction is set aside."
        )
        
        # Test individual extractions
        sections = extract_sections(sample_text)
        self.assertTrue(any("Section 302" in s for s in sections))
        self.assertTrue(any("Article 21" in s for s in sections))
        
        citations = extract_citations(sample_text)
        self.assertIn("AIR 2021 SC 123", citations)
        self.assertIn("2020 (1) SCC 456", citations)
        
        judges = extract_judges(sample_text)
        self.assertIn("Justice D.Y. Chandrachud", judges)
        
        verdicts = extract_verdict(sample_text)
        self.assertIn("Appeal Allowed", verdicts)
        self.assertIn("Conviction Set Aside", verdicts)
        
        # Test full extraction dict
        entities = extract_all_entities(sample_text, case_title="State vs. XYZ")
        self.assertIn("State", entities["parties"])
        self.assertIn("XYZ", entities["parties"])
        self.assertTrue(len(entities["sections"]) > 0)

    def test_summarization_pipeline(self):
        text = (
            "Sentence one is about the case background. "
            "Sentence two discusses the evidence. "
            "Sentence three mentions the legal issues. "
            "Sentence four talks about Section 302 IPC. "
            "Sentence five covers the lower court conviction. "
            "Sentence six outlines the appeal. "
            "Sentence seven presents the argument of the petitioner. "
            "Sentence eight presents the argument of the respondent. "
            "Sentence nine contains the judge's analysis. "
            "Sentence ten is the final decision allowing the appeal."
        )
        
        sentences = split_sentences(text)
        self.assertGreater(len(sentences), 5)
        
        # Extractive TF-IDF
        extractive = extract_tfidf_summary(text, target_sentence_count=3)
        self.assertTrue(len(extractive) > 0)
        
        # Main summary call (hybrid or extractive fallback)
        summary = summarize_judgment(text, summary_type="extractive")
        self.assertTrue(len(summary) > 0)

    def test_database_operations(self):
        title = "Test Case Title vs. Test Respondent"
        text = "This is full judgment text with Section 302 IPC mentions."
        summary = "This is a summary of the test case."
        entities = {"sections": ["Section 302 IPC"], "citations": [], "judges": [], "parties": ["Test Case Title", "Test Respondent"], "verdicts": []}
        
        # Save
        judgment_id = save_judgment(title, text, summary, entities)
        self.assertGreater(judgment_id, 0)
        
        # Fetch by ID
        case = get_judgment_by_id(judgment_id)
        self.assertIsNotNone(case)
        self.assertEqual(case["case_title"], title)
        self.assertEqual(case["summary"], summary)
        self.assertIn("Section 302 IPC", case["entities"]["sections"])
        
        # List cases
        all_cases = get_all_judgments()
        self.assertTrue(any(c["id"] == judgment_id for c in all_cases))
        
        # Search
        search_results = search_judgments("Test Respondent")
        self.assertTrue(any(c["id"] == judgment_id for c in search_results))
        
        # Delete
        deleted = delete_judgment(judgment_id)
        self.assertTrue(deleted)
        
        # Verify deleted
        case_after_deletion = get_judgment_by_id(judgment_id)
        self.assertIsNone(case_after_deletion)

if __name__ == "__main__":
    unittest.main()

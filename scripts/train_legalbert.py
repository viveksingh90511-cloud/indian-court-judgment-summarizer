#!/usr/bin/env python3
"""
Training script template for fine-tuning LegalBERT on Indian court judgments for summarization.
This script utilizes an Encoder-Decoder framework where both the encoder and decoder are initialized
from `nlpaueb/legal-bert-base-uncased`, allowing BERT (typically encoder-only) to be trained for
sequence-to-sequence abstractive summarization.
"""

import os
import argparse
import json
import torch
from torch.utils.data import Dataset
from transformers import (
    BertTokenizer,
    EncoderDecoderModel,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq
)

# Optional ROUGE score check
try:
    import evaluate
    rouge = evaluate.load("rouge")
except ImportError:
    rouge = None


class LegalJudgmentDataset(Dataset):
    """
    Custom Dataset class representing legal judgments and target summaries.
    Expects data in JSON format:
    [
        {"judgment_text": "...", "summary": "..."},
        ...
    ]
    """
    def __init__(self, data_path: str, tokenizer: BertTokenizer, max_input_len: int = 512, max_target_len: int = 128):
        self.tokenizer = tokenizer
        self.max_input_len = max_input_len
        self.max_target_len = max_target_len
        
        # Load JSON data
        if os.path.exists(data_path):
            with open(data_path, "r", encoding="utf-8") as f:
                self.data = json.load(f)
        else:
            print(f"Warning: {data_path} not found. Generating mock training samples.")
            # Mock data for demonstration purposes
            self.data = [
                {
                    "judgment_text": "In the Supreme Court of India. The petitioner challenged the conviction under Section 302 of the Indian Penal Code. The High Court rejected the bail. After reviewing evidence, the Supreme Court allowed the appeal and acquitted the accused.",
                    "summary": "The Supreme Court allowed the appeal and acquitted the accused, setting aside the High Court's bail rejection for an IPC 302 charge."
                }
            ] * 10  # 10 identical samples to allow script compilation/dry-run

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        
        # Tokenize source text
        inputs = self.tokenizer(
            item["judgment_text"],
            max_length=self.max_input_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        # Tokenize target text (summary)
        targets = self.tokenizer(
            item["summary"],
            max_length=self.max_target_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        # Format labels: replacing pad token id with -100 so it is ignored by PyTorch CrossEntropyLoss
        labels = targets["input_ids"].squeeze(0)
        labels[labels == self.tokenizer.pad_token_id] = -100
        
        return {
            "input_ids": inputs["input_ids"].squeeze(0),
            "attention_mask": inputs["attention_mask"].squeeze(0),
            "decoder_input_ids": targets["input_ids"].squeeze(0),  # Required for seq2seq model training
            "decoder_attention_mask": targets["attention_mask"].squeeze(0),
            "labels": labels
        }


def compute_metrics(eval_pred, tokenizer):
    """Computes ROUGE metrics for model summaries during evaluation."""
    if rouge is None:
        return {}
        
    predictions, labels = eval_pred
    # Replace -100 in labels as we can't decode them directly
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    
    decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
    
    # Calculate ROUGE scores
    result = rouge.compute(predictions=decoded_preds, references=decoded_labels, use_stemmer=True)
    # Convert percentages to decimals
    result = {key: value * 100 for key, value in result.items()}
    
    return {k: round(v, 4) for k, v in result.items()}


def main():
    parser = argparse.ArgumentParser(description="Fine-tune LegalBERT on legal judgments.")
    parser.add_argument("--train_data", type=str, default="data/train.json", help="Path to training JSON data file")
    parser.add_argument("--val_data", type=str, default="data/val.json", help="Path to validation JSON data file")
    parser.add_argument("--output_dir", type=str, default="./results_legalbert", help="Directory to save checkpoint weights")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size for training and evaluation")
    parser.add_argument("--learning_rate", type=float, default=5e-5, help="Learning rate for AdamW optimizer")
    args = parser.parse_args()

    # Create directories
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.train_data) or ".", exist_ok=True)

    print("Initializing LegalBERT Tokenizer...")
    # Load BERT Tokenizer from HuggingFace
    model_name = "nlpaueb/legal-bert-base-uncased"
    tokenizer = BertTokenizer.from_pretrained(model_name)

    print("Building LegalBERT Encoder-Decoder Summarizer Model...")
    # BERT is encoder-only, so we link two LegalBERT modules together to build a Seq2Seq summarizer
    model = EncoderDecoderModel.from_encoder_decoder_pretrained(model_name, model_name)
    
    # Set model config parameters for generation
    model.config.decoder_start_token_id = tokenizer.cls_token_id
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.vocab_size = model.config.decoder.vocab_size

    # Configure beam search parameters for validation generation
    model.config.max_length = 128
    model.config.min_length = 30
    model.config.no_repeat_ngram_size = 3
    model.config.early_stopping = True
    model.config.length_penalty = 2.0
    model.config.num_beams = 4

    print("Loading datasets...")
    train_dataset = LegalJudgmentDataset(args.train_data, tokenizer)
    val_dataset = LegalJudgmentDataset(args.val_data, tokenizer)

    # Data collator manages padding of batch samples dynamically
    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

    print("Configuring PyTorch Seq2Seq Training Parameters...")
    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=0.01,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        logging_dir=f"{args.output_dir}/logs",
        logging_steps=10,
        eval_accumulation_steps=1,
        predict_with_generate=True,  # Enables generating summaries during evaluation metrics step
        fp16=torch.cuda.is_available(),  # Enable mixed precision if GPU is available
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="loss" if rouge is None else "eval_rougeL",
        report_to="none"  # Disable wandb/tensorboard logging noise
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
        compute_metrics=lambda x: compute_metrics(x, tokenizer)
    )

    print("Starting Model Training Loop...")
    trainer.train()

    print("Saving final fine-tuned LegalBERT model parameters...")
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print("Fine-tuning completed successfully!")


if __name__ == "__main__":
    main()

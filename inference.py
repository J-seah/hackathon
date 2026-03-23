import pandas as pd
import numpy as np
import torch
import joblib
import os
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm

# ==========================================
# CONFIGURATION
# ==========================================
TEST_METADATA = "test_metadata.csv" # Update filename if Blackboard uses a different name
MODEL_PATH = "models/automate_raw_model.pkl"
SUBMISSION_FILE = "submission_predictions.csv"

# ==========================================
# 1. BERT EMBEDDING EXTRACTOR (Must match training exactly)
# ==========================================
def get_bert_embeddings(text_list, batch_size=16):
    model_name = "distilbert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    
    embeddings = []
    for i in tqdm(range(0, len(text_list), batch_size), desc="Encoding Test Abstracts"):
        batch = [str(t)[:512] for t in text_list[i : i + batch_size]]
        inputs = tokenizer(batch, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
        
        with torch.no_grad():
            outputs = model(**inputs)
        
        batch_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
        embeddings.append(batch_embeddings)
        
    return np.vstack(embeddings)

# ==========================================
# 2. INFERENCE EXECUTION
# ==========================================
if __name__ == "__main__":
    print("--- STARTING INFERENCE ---")
    
    # 1. Load Test Data
    if not os.path.exists(TEST_METADATA):
        print(f"CRITICAL ERROR: {TEST_METADATA} not found. Check the filename!")
        exit()
        
    test_df = pd.read_csv(TEST_METADATA)
    print(f"Loaded {len(test_df)} test rows.")

    # 2. Feature Engineering (Must match training features)
    test_df['author_count'] = test_df['authors'].fillna('').apply(lambda x: len(str(x).split(',')))
    test_df['title_len'] = test_df['title'].fillna('').apply(len)
    test_df['abstract_len'] = test_df['abstract'].fillna('').apply(len)
    
    num_features = ['author_count', 'title_len', 'abstract_len']
    X_meta = test_df[num_features].fillna(0).values
    
    # 3. Generate BERT Embeddings
    print("Generating BERT embeddings for test set...")
    X_bert = get_bert_embeddings(test_df['abstract'].fillna("").tolist())
    
    # 4. Combine Features
    X_test = np.hstack([X_meta, X_bert])
    
    # 5. Load Model and Predict
    print("Loading pre-trained model...")
    model = joblib.load(MODEL_PATH)
    
    # Probabilistic predictions for the positive class (published)
    probs = model.predict_proba(X_test)[:, 1]
    
    # 6. Format Submission
    submission = pd.DataFrame({
        'paper_id': test_df['paper_id'],
        'probability': probs
    })
    
    submission.to_csv(SUBMISSION_FILE, index=False)
    print(f"\nSUCCESS: Submission file saved to {SUBMISSION_FILE}")

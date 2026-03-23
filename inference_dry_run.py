import pandas as pd
import numpy as np
import torch
import joblib
import os
import glob
from bs4 import BeautifulSoup
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm

# ==========================================
# CONFIGURATION
# ==========================================
# TEMPORARY SETTINGS FOR DRY RUN
TEST_METADATA = "dry_run_metadata.csv" 
TEST_XML_DIR = "dry_run_xml" 
MODEL_PATH = "models/automate_raw_model.pkl"
SUBMISSION_FILE = "dry_run_submission.csv"

# ==========================================
# 1. HELPER FUNCTIONS
# ==========================================
def extract_conclusion(soup):
    """Targeted search for the conclusion section in XML."""
    concl = soup.find('sec', {'sec-type': 'conclusion'})
    if concl: return concl.text.strip()
    for title in soup.find_all('title'):
        if 'conclusion' in title.text.lower():
            parent = title.parent
            if parent: return parent.text.strip()
    body = soup.find('body')
    if body:
        paras = body.find_all('p')
        if len(paras) > 2: return " ".join([p.text for p in paras[-2:]]).strip()
    return ""

def get_bert_embeddings(text_list, batch_size=16):
    model_name = "distilbert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    
    embeddings = []
    for i in tqdm(range(0, len(text_list), batch_size), desc="Encoding Test Texts"):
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
    print("--- STARTING 18:00 INFERENCE PIPELINE ---")
    
    # 1. Load Test Data
    if not os.path.exists(TEST_METADATA):
        print(f"CRITICAL ERROR: {TEST_METADATA} not found. Check the filename!")
        exit()
        
    test_df = pd.read_csv(TEST_METADATA)
    print(f"Loaded {len(test_df)} test rows.")

    # 2. Fast XML Parsing for Test Conclusions
    print("Extracting conclusions from test XMLs (should take <30 seconds)...")
    all_test_xmls = glob.glob(os.path.join(TEST_XML_DIR, "**/*.xml"), recursive=True)
    conclusions_dict = {}
    
    for f in all_test_xmls:
        try:
            with open(f, 'r', encoding='utf-8') as file:
                soup = BeautifulSoup(file.read(), 'xml')
            paper_id = os.path.basename(f).split('.')[0]
            conclusions_dict[paper_id] = extract_conclusion(soup)
        except Exception:
            pass
            
    # Map conclusions to the dataframe safely
    test_df['conclusion'] = test_df['paper_id'].map(conclusions_dict).fillna("")

    # 3. Feature Engineering (NOW MATCHES TRAINING)
    print("Engineering features...")
    test_df['author_count'] = test_df['authors'].fillna('').apply(lambda x: len(str(x).split(',')))
    test_df['title_len'] = test_df['title'].fillna('').apply(len)
    test_df['abstract_len'] = test_df['abstract'].fillna('').apply(len)
    test_df['has_funder'] = test_df['funder'].notna().astype(int)
    
    top_unis = ['oxford', 'cambridge', 'harvard', 'stanford', 'mit', 'max planck', 'ucl', 'imperial', 'yale', 'princeton']
    test_df['is_top_tier_uni'] = test_df['author_corresponding_institution'].astype(str).str.lower().apply(
        lambda x: 1 if any(uni in x for uni in top_unis) else 0
    )
    
    num_features = ['author_count', 'title_len', 'abstract_len', 'has_funder', 'is_top_tier_uni']
    X_meta = test_df[num_features].fillna(0).values
    
    # 4. Generate Head+Tail BERT Embeddings
    print("Combining Abstract + Conclusion for Head+Tail encoding...")
    combined_text = []
    for abs_text, concl_text in zip(test_df['abstract'].fillna(""), test_df['conclusion']):
        head = " ".join(str(abs_text).split()[:256])
        tail = " ".join(str(concl_text).split()[-255:])
        combined_text.append(head + " [SEP] " + tail)
        
    X_bert = get_bert_embeddings(combined_text)
    
    # 5. Combine Features
    X_test = np.hstack([X_meta, X_bert])
    
    # 6. Load Model and Predict
    print("Loading pre-trained model...")
    model = joblib.load(MODEL_PATH)
    
    probs = model.predict_proba(X_test)[:, 1]
    
    # 7. Format Submission
    submission = pd.DataFrame({
        'paper_id': test_df['paper_id'],
        'probability': probs
    })
    
    submission.to_csv(SUBMISSION_FILE, index=False)
    print(f"\nSUCCESS: Submission file saved to {SUBMISSION_FILE}")
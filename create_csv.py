import os
import glob
import pandas as pd
from bs4 import BeautifulSoup
from tqdm import tqdm

DATA_DIR = "fulltext_xml" 
METADATA_FILE = "metadata_train.csv" # Assuming this is your metadata file name
LABELS_FILE = "y_train.csv"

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
        if len(paras) > 2:
            return " ".join([p.text for p in paras[-2:]]).strip()
    return "" 

if __name__ == "__main__":
    print("1. Loading base metadata and labels...")
    meta_df = pd.read_csv(METADATA_FILE)
    labels_df = pd.read_csv(LABELS_FILE)
    df = meta_df.merge(labels_df, on='paper_id', how='inner')
    
    print("\n2. Scanning XMLs to extract conclusions...")
    all_files = glob.glob(os.path.join(DATA_DIR, "*.xml"))
    
    conclusions_data = []
    # Added tqdm so you don't have to guess if it has frozen!
    for f in tqdm(all_files, desc="Parsing XMLs"):
        try:
            with open(f, 'r', encoding='utf-8') as file:
                soup = BeautifulSoup(file.read(), 'xml')
            
            paper_id = os.path.basename(f).split('.')[0]
            concl_text = extract_conclusion(soup)
            conclusions_data.append({'paper_id': paper_id, 'conclusion': concl_text})
        except Exception as e:
            pass # Skip broken files silently to keep the speed up
            
    concl_df = pd.DataFrame(conclusions_data)
    
    print("\n3. Merging conclusions into the main dataset...")
    df_final = df.merge(concl_df, on='paper_id', how='left')
    
    # Save this as our master file for the automate_raw pipeline
    os.makedirs('./data', exist_ok=True)
    df_final.to_csv('./data/parsed_train_data.csv', index=False)
    print("\nSUCCESS: Saved parsed data WITH CONCLUSIONS to ./data/parsed_train_data.csv.")
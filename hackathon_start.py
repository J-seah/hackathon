import os
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from bs4 import BeautifulSoup
from tqdm import tqdm 
# ==========================================
# CONFIGURATION
# ==========================================
DATA_DIR = "fulltext_xml" 
LABELS_FILE = "y_train.csv"
METADATA_FILE = "metadata_train.csv"

# ==========================================
# 1. PARSING THE MESSY XML
# ==========================================
def load_and_merge_data(metadata_path, labels_path):
    # Load the files
    meta_df = pd.read_csv(metadata_path)
    labels_df = pd.read_csv(labels_path)
    
    # Merge on paper_id
    df = meta_df.merge(labels_df, on='paper_id', how='inner')
    
    # Quick Feature Engineering
    # 1. Author Count: Split by comma/semicolon and count
    df['author_count'] = df['authors'].fillna('').apply(lambda x: len(str(x).split(',')))
    
    # 2. Text Lengths
    df['title_len'] = df['title'].fillna('').apply(len)
    df['abstract_len'] = df['abstract'].fillna('').apply(len)
    
    # 3. Clean Categories (Top 10 only to avoid noise)
    top_cats = df['category'].value_counts().nlargest(10).index
    df['category_clean'] = df['category'].apply(lambda x: x if x in top_cats else 'Other')
    
    print(f"Dataset ready: {df.shape[0]} rows and {df.shape[1]} columns.")
    return df

def parse_preprint_xml(filepath):
    """
    Parses a single XML preprint file and extracts key metadata and text.
    """
    with open(filepath, 'r', encoding='utf-8') as file:
        content = file.read()
        
    soup = BeautifulSoup(content, 'xml')
    
    # Initialise a dictionary to hold this paper's data
    paper_data = {
        'paper_id': os.path.basename(filepath).split('.')[0],
        'title': getattr(soup.find('article-title'), 'text', np.nan),
        'abstract': getattr(soup.find('abstract'), 'text', np.nan),
        'author_count': len(soup.find_all('contrib', {'contrib-type': 'author'})),
        'ref_count': len(soup.find_all('ref')),
        'conclusion': extract_conclusion(soup) # <--- THIS IS THE NEW LINE
    }
    
    return paper_data

def load_all_preprints(data_dir):
    """Iterates through the directory, parses all XMLs, and returns a DataFrame."""
    print(f"Loading XMLs from {data_dir}...")
    
    # CRITICAL FIX: The ** and recursive=True ensures it looks inside all subfolders
    all_files = glob.glob(os.path.join(data_dir, "**/*.xml"), recursive=True)
    
    parsed_data = []
    
    # ADDED TQDM so you have a progress bar
    for f in tqdm(all_files, desc="Parsing XMLs"):
        try:
            parsed_data.append(parse_preprint_xml(f))
        except Exception as e:
            pass # Silenced the print statement so it doesn't flood your console
            
    df = pd.DataFrame(parsed_data)
    print(f"\nLoaded {len(df)} preprints.")
    return df

def extract_conclusion(soup):
    """Targeted search for the conclusion section in XML."""
    # Strategy 1: Look for explicit sec-type
    concl = soup.find('sec', {'sec-type': 'conclusion'})
    if concl:
        return concl.text.strip()
    
    # Strategy 2: Look for a section title containing 'Conclusion'
    for title in soup.find_all('title'):
        if 'conclusion' in title.text.lower():
            parent = title.parent
            if parent:
                return parent.text.strip()
                
    # Strategy 3: Fallback - grab the last 2 paragraphs of the body
    body = soup.find('body')
    if body:
        paras = body.find_all('p')
        if len(paras) > 2:
            return " ".join([p.text for p in paras[-2:]]).strip()
            
    return "" # Return empty if nothing found

# ==========================================
# 2. EXPLORATORY DATA ANALYSIS (EDA)
# ==========================================
def run_quick_eda(df, labels_df=None):
    """Runs a lightning-fast EDA to check target balance and missing values."""
    print("\n--- QUICK EDA REPORT ---")
    
    # Merge labels if provided
    if labels_df is not None:
        df = df.merge(labels_df, on='paper_id', how='left')
    
    # 1. Check Target Balance
    if 'outcome' in df.columns: # Assuming 'outcome' is the target column name
        print("\n1. Target Distribution:")
        print(df['outcome'].value_counts(normalize=True) * 100)
        
        sns.countplot(data=df, x='outcome')
        plt.title('Distribution of Publication Status')
        plt.show()
    else:
        print("\n1. Target Distribution: Target column not found.")

    # 2. Missing Values Check
    print("\n2. Missing Values (%):")
    missing_pct = (df.isnull().sum() / len(df)) * 100
    print(missing_pct[missing_pct > 0].sort_values(ascending=False))
    
    # 3. Quick Text Length Analysis (Feature Engineering Preview)
    print("\n3. Text Feature Distributions:")
    if 'abstract' in df.columns:
        df['abstract_length'] = df['abstract'].astype(str).apply(len)
        print(df.groupby('outcome')['abstract_length'].describe() if 'outcome' in df.columns else df['abstract_length'].describe())
        
        sns.boxplot(data=df, x='outcome', y='abstract_length')
        plt.title('Abstract Length by Publication Status')
        plt.show()

    return df

# ==========================================
# EXECUTION SCRIPT
# ==========================================
if __name__ == "__main__":
    # 1. Load the fast metadata
    print("Loading and merging data from CSVs...")
    df_clean = load_and_merge_data(METADATA_FILE, LABELS_FILE)
    
    # 2. Extract the conclusions from the XMLs 
    print("\nScanning XMLs to extract conclusions (this might take 2-5 minutes)...")
    xml_df = load_all_preprints(DATA_DIR)
    
    # 3. Merge the conclusions into our clean dataset
    if not xml_df.empty:
        # We only need the ID and the conclusion from the XMLs
        df_clean = df_clean.merge(xml_df[['paper_id', 'conclusion']], on='paper_id', how='left')
    else:
        print("Warning: XML parsing failed. Creating empty conclusion column.")
        df_clean['conclusion'] = ""
    
    # 4. Run EDA 
    run_quick_eda(df_clean, labels_df=None)
    
    # 5. Save the final mega-dataset
    os.makedirs('./data', exist_ok=True)
    df_clean.to_csv('./data/parsed_train_data.csv', index=False)
    print("\nSaved parsed data to ./data/parsed_train_data.csv.")
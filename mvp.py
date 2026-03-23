# ==========================================
# 2. MAIN PIPELINE
# ==========================================
if __name__ == "__main__":
    from sklearn.model_selection import RandomizedSearchCV 
    
    # Load the parsed data from Phase 1
    df = pd.read_csv('./data/parsed_train_data.csv')
    
    # ==========================================
    # --- 1. ENGINEER TABULAR FEATURES FIRST ---
    # ==========================================
    print("Engineering quick tabular features...")
    
    # The Funder Flag (1 if a funder is listed, 0 if it is NaN)
    df['has_funder'] = df['funder'].notna().astype(int)
    
    # The Top-Tier Institution Flag
    top_unis = ['oxford', 'cambridge', 'harvard', 'stanford', 'mit', 'max planck', 'ucl', 'imperial', 'yale', 'princeton']
    df['is_top_tier_uni'] = df['author_corresponding_institution'].astype(str).str.lower().apply(
        lambda x: 1 if any(uni in x for uni in top_unis) else 0
    )
    
    # --- Feature Selection ---
    num_features = ['author_count', 'title_len', 'abstract_len', 'has_funder', 'is_top_tier_uni'] 
    X_meta = df[num_features].fillna(0).values
    
    # ==========================================
    # --- 2. EXTRACT TEXT FEATURES (HEAD + TAIL) ---
    # ==========================================
    print("Combining Abstract and Conclusion for Head+Tail encoding...")
    
    combined_text = []
    # Make sure we handle missing text safely
    for abs_text, concl_text in zip(df['abstract'].fillna(""), df['conclusion'].fillna("")):
        head = " ".join(str(abs_text).split()[:256])
        tail = " ".join(str(concl_text).split()[-255:])
        combined_text.append(head + " [SEP] " + tail) 

    print("Generating BERT embeddings (this may take a few mins)...")
    # Feed the new combined text into BERT instead of just the abstract
    X_bert = get_bert_embeddings(combined_text) 
    
    # Combine Metadata + BERT
    X = np.hstack([X_meta, X_bert])
    y = df['outcome'].astype(int).to_numpy() 
    
    # ==========================================
    # --- 3. BASELINE CROSS-VALIDATION ---
    # ==========================================
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = []

    print("\nStarting Baseline Cross-Validation...")
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        model = LGBMClassifier(n_estimators=500, learning_rate=0.05, random_state=42, verbose=-1)
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)])
        
        preds = np.asarray(model.predict_proba(X_val))[:, 1]
        auc = roc_auc_score(y_val, preds)
        scores.append(auc)
        print(f"Fold {fold+1} ROC-AUC: {auc:.4f}")
   
    print(f"\nAverage Baseline ROC-AUC: {np.mean(scores):.4f}")

    # ==========================================
    # --- 4. HYPERPARAMETER TUNING ---
    # ==========================================
    print("\nStarting Hyperparameter Tuning (Randomized Search)...")

    param_grid = {
        'n_estimators': [500, 1000],
        'learning_rate': [0.01, 0.05, 0.1],
        'num_leaves': [20, 31, 40, 60],
        'feature_fraction': [0.7, 0.8, 0.9],
        'min_child_samples': [10, 20, 30],
        'reg_alpha': [0.1, 0.5], 
        'reg_lambda': [0.1, 0.5] 
    }

    lgbm = LGBMClassifier(random_state=42, verbose=-1, importance_type='gain')

    tuning_search = RandomizedSearchCV(
        estimator=lgbm,
        param_distributions=param_grid,
        n_iter=20,
        scoring='roc_auc',
        cv=3, 
        verbose=1,
        random_state=42,
        n_jobs=-1 
    )

    tuning_search.fit(X, y)

    print(f"\nBest Score Found: {tuning_search.best_score_:.4f}")
    print(f"Best Params: {tuning_search.best_params_}")

    # ==========================================
    # --- 5. SAVE THE ULTIMATE TUNED MODEL ---
    # ==========================================
    os.makedirs('models', exist_ok=True)
    final_model = tuning_search.best_estimator_
    joblib.dump(final_model, 'models/automate_raw_model.pkl')
    print("\nSUCCESS: Tuned model saved to models/automate_raw_model.pkl")
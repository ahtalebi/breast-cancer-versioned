"""
Load and save Breast Cancer Wisconsin dataset
"""

from sklearn.datasets import load_breast_cancer
import pandas as pd
import numpy as np

def load_and_save():
    """Load breast cancer dataset and save as CSV"""
    print("📊 Loading Breast Cancer Wisconsin dataset...")
    
    # Load from sklearn
    data = load_breast_cancer()
    
    # Create DataFrame
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['target'] = data.target
    df['target_name'] = df['target'].map({0: 'malignant', 1: 'benign'})
    
    # Save to CSV
    df.to_csv('data/breast_cancer.csv', index=False)
    
    print(f"✅ Saved breast_cancer.csv")
    print(f"\n📈 Dataset Info:")
    print(f"   Samples: {len(df)}")
    print(f"   Features: {len(data.feature_names)}")
    print(f"   Classes: {data.target_names}")
    print(f"\n🎯 Target Distribution:")
    print(df['target_name'].value_counts())
    print(f"\n📝 Feature names:")
    for i, name in enumerate(data.feature_names[:5]):
        print(f"   {i+1}. {name}")
    print(f"   ... and {len(data.feature_names)-5} more")
    
    # Save feature description
    with open('data/DATASET_INFO.md', 'w') as f:
        f.write("# Breast Cancer Wisconsin Dataset\n\n")
        f.write(f"**Source:** scikit-learn built-in dataset\n\n")
        f.write(f"**Samples:** {len(df)}\n")
        f.write(f"**Features:** {len(data.feature_names)}\n\n")
        f.write("## Target Classes\n")
        f.write("- 0: malignant (cancerous)\n")
        f.write("- 1: benign (non-cancerous)\n\n")
        f.write("## Features\n")
        for name in data.feature_names:
            f.write(f"- {name}\n")
    
    print(f"\n✅ Saved data/DATASET_INFO.md")
    
    return df

if __name__ == "__main__":
    load_and_save()

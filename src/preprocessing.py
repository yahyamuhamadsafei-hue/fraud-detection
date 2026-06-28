import pandas as pd
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

def load_data(path):
    """Load dataset"""
    df = pd.read_csv(path)
    return df

def preprocess(df):
    """Clean dan prepare data"""
    # Drop duplicates
    df = df.drop_duplicates()
    
    # Separate features dan target
    X = df.drop('Class', axis=1)
    y = df['Class']
    
    # Scale features (except Time, Amount)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Handle imbalanced data with SMOTE
    smote = SMOTE()
    X_resampled, y_resampled = smote.fit_resample(X_scaled, y)
    
    return X_resampled, y_resampled, scaler

if __name__ == "__main__":
    df = load_data('data/creditcard.csv')
    print(f"Dataset shape: {df.shape}")
    print(f"Class distribution:\n{df['Class'].value_counts()}")
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import warnings

# Suppress warnings for a cleaner output
warnings.filterwarnings('ignore')

def create_mock_data():
    """
    Creates a mock DataFrame similar to the BigMart Sales dataset
    to make this script runnable.
    """
    data = {
        'Item_Identifier': ['FDA15', 'DRC01', 'FDN15', 'FDX07', 'NCD19', 'FDP36', 'FDO10', 'FDP10', 'FDH17', 'FDU28'],
        'Item_Weight': [9.3, 5.92, 17.5, 19.2, 8.93, 10.395, 13.65, np.nan, 16.2, 19.2],
        'Item_Fat_Content': ['Low Fat', 'Regular', 'Low Fat', 'Regular', 'Low Fat', 'Regular', 'Low Fat', 'Low Fat', 'Regular', 'Regular'],
        'Item_Visibility': [0.016047, 0.019278, 0.01676, 0.0, 0.0, 0.0, 0.12747, 0.12876, 0.016687, 0.09445],
        'Item_Type': ['Dairy', 'Soft Drinks', 'Meat', 'Fruits and Vegetables', 'Household', 'Baking Goods', 'Snack Foods', 'Snack Foods', 'Frozen Foods', 'Frozen Foods'],
        'Item_MRP': [249.8092, 48.2692, 141.618, 182.095, 53.8614, 51.4008, 57.6588, 107.7622, 96.9726, 187.553],
        'Outlet_Identifier': ['OUT049', 'OUT018', 'OUT049', 'OUT010', 'OUT013', 'OUT018', 'OUT013', 'OUT027', 'OUT045', 'OUT017'],
        'Outlet_Establishment_Year': [1999, 2009, 1999, 1998, 1987, 2009, 1987, 1985, 2002, 2007],
        'Outlet_Size': ['Medium', 'Medium', 'Medium', np.nan, 'High', 'Medium', 'High', 'Medium', np.nan, np.nan],
        'Outlet_Location_Type': ['Tier 1', 'Tier 3', 'Tier 1', 'Tier 3', 'Tier 3', 'Tier 3', 'Tier 3', 'Tier 3', 'Tier 2', 'Tier 2'],
        'Outlet_Type': ['Supermarket Type1', 'Supermarket Type2', 'Supermarket Type1', 'Grocery Store', 'Supermarket Type1', 'Supermarket Type2', 'Supermarket Type1', 'Supermarket Type3', 'Supermarket Type1', 'Supermarket Type1'],
        'Item_Outlet_Sales': [3735.138, 443.4228, 2097.27, 732.38, 994.7052, 556.6088, 343.5528, 4022.7636, 1076.5986, 4710.535]
    }
    # Add more data to make it slightly more realistic
    more_data = {
        'Item_Identifier': ['FDY38', 'FDC37', 'FDC14', 'FDV20', 'DRJ59', 'FDE51', 'FDC14', 'FDV38', 'NCS29', 'FDI16'],
        'Item_Weight': [np.nan, 15.5, np.nan, 15.7, 11.6, 5.925, 15.5, 19.1, 10.0, 14.0],
        'Item_Fat_Content': ['Regular', 'Low Fat', 'Regular', 'Regular', 'lf', 'Regular', 'reg', 'Low Fat', 'Low Fat', 'Regular'],
        'Item_Visibility': [0.118599, 0.057557, 0.072222, 0.068815, 0.034604, 0.045638, 0.072222, 0.117909, 0.035186, 0.101874],
        'Item_Type': ['Dairy', 'Baking Goods', 'Canned', 'Fruits and Vegetables', 'Soft Drinks', 'Dairy', 'Canned', 'Dairy', 'Health and Hygiene', 'Frozen Foods'],
        'Item_MRP': [174.9054, 151.0708, 45.3086, 128.0968, 39.1164, 178.6028, 45.3086, 256.0968, 140.2154, 55.4956],
        'Outlet_Identifier': ['OUT027', 'OUT013', 'OUT019', 'OUT046', 'OUT045', 'OUT046', 'OUT017', 'OUT018', 'OUT035', 'OUT045'],
        'Outlet_Establishment_Year': [1985, 1987, 1985, 1997, 2002, 1997, 2007, 2009, 2004, 2002],
        'Outlet_Size': ['Medium', 'High', 'Small', 'Small', np.nan, 'Small', np.nan, 'Medium', 'Small', np.nan],
        'Outlet_Location_Type': ['Tier 3', 'Tier 3', 'Tier 1', 'Tier 1', 'Tier 2', 'Tier 1', 'Tier 2', 'Tier 3', 'Tier 2', 'Tier 2'],
        'Outlet_Type': ['Supermarket Type3', 'Supermarket Type1', 'Grocery Store', 'Supermarket Type1', 'Supermarket Type1', 'Supermarket Type1', 'Supermarket Type1', 'Supermarket Type2', 'Supermarket Type1', 'Supermarket Type1'],
        'Item_Outlet_Sales': [2793.6864, 2284.062, 133.2258, 2065.5488, 308.9312, 3415.5532, 797.3462, 4097.5488, 2097.231, 1512.0816]
    }
    df = pd.DataFrame(data)
    df_more = pd.DataFrame(more_data)
    return pd.concat([df, df_more], ignore_index=True)

def clean_and_feature_engineer(df):
    """
    Applies data cleaning and feature engineering steps.
    """
    # 1. Data Cleaning: Standardize Item_Fat_Content
    df['Item_Fat_Content'] = df['Item_Fat_Content'].replace({'lf': 'Low Fat', 'reg': 'Regular', 'low fat': 'Low Fat'})
    
    # 2. Feature Engineering: Create Outlet_Age
    # Using 2025 as the current year for calculation
    df['Outlet_Age'] = 2025 - df['Outlet_Establishment_Year']
    
    # 3. Feature Engineering: Get Item_Category from Identifier
    df['Item_Category'] = df['Item_Identifier'].apply(lambda x: x[0:2])
    # We can map these to more meaningful names
    df['Item_Category'] = df['Item_Category'].map({'FD': 'Food', 'DR': 'Drinks', 'NC': 'Non-Consumable'})
    
    # 4. Data Cleaning: Correct Item_Visibility = 0
    # Replace 0 visibility with the mean visibility for that item
    item_visibility_mean = df.pivot_table(values='Item_Visibility', index='Item_Identifier', aggfunc='mean')
    
    # Find indices where visibility is 0
    zero_visibility_mask = (df['Item_Visibility'] == 0)
    
    # Apply the mean visibility
    df.loc[zero_visibility_mask, 'Item_Visibility'] = df.loc[zero_visibility_mask, 'Item_Identifier'].map(item_visibility_mean['Item_Visibility'])
    
    # If an item *only* had 0 visibility, it will still be 0. Replace with overall mean.
    df['Item_Visibility'] = df['Item_Visibility'].replace(0, df['Item_Visibility'].mean())
    
    return df

def build_model_pipeline():
    """
    Builds a scikit-learn pipeline for preprocessing and modeling.
    """
    
    # We will impute missing Item_Weight with the median
    # We will scale all numeric features
    numeric_features = ['Item_Weight', 'Item_Visibility', 'Item_MRP', 'Outlet_Age']
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    # We will impute missing Outlet_Size with the mode (most frequent)
    # We will one-hot encode all categorical features
    categorical_features = [
        'Item_Fat_Content', 'Item_Type', 'Outlet_Identifier', 'Outlet_Size',
        'Outlet_Location_Type', 'Outlet_Type', 'Item_Category'
    ]
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    # Combine transformers using ColumnTransformer
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ],
        remainder='drop' # Drop columns we didn't specify
    )

    # Create the final pipeline with the preprocessor and the model
    # We use RandomForestRegressor, a good baseline model
    model_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))
    ])
    
    return model_pipeline

def main():
    """
    Main function to run the pipeline.
    """
    print("1. Creating mock data...")
    df = create_mock_data()
    
    print("\nOriginal Data (first 5 rows):")
    print(df.head())
    
    print("\n2. Cleaning data and engineering features...")
    df_processed = clean_and_feature_engineer(df)
    
    print("\nProcessed Data (first 5 rows):")
    print(df_processed.head())

    # 3. Define Features (X) and Target (y)
    # Item_Identifier is a unique ID and should be dropped
    # Outlet_Establishment_Year was used to create Outlet_Age
    # Item_Outlet_Sales is our target
    X = df_processed.drop(columns=['Item_Outlet_Sales', 'Item_Identifier', 'Outlet_Establishment_Year'])
    y = df_processed['Item_Outlet_Sales']
    
    # 4. Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"\n3. Splitting data: {len(X_train)} train samples, {len(X_test)} test samples.")
    
    # 5. Build and train the model
    print("4. Building model pipeline...")
    pipeline = build_model_pipeline()
    
    print("5. Training model...")
    pipeline.fit(X_train, y_train)
    
    # 6. Evaluate the model
    print("6. Evaluating model...")
    y_pred = pipeline.predict(X_test)
    
    # Calculate metrics
    # Using np.sqrt to get Root Mean Squared Error (RMSE)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    print("\n--- Model Evaluation ---")
    print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
    print(f"R-squared (R2) Score:         {r2:.2f}")
    print("--------------------------")
    
    # Show some predictions
    print("\nSample Predictions:")
    predictions_df = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred})
    print(predictions_df.head())

if __name__ == "__main__":
    main()
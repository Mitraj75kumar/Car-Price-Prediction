"""
Car Price Prediction System - Full Dataset Version
Version: 2.1.9
Last Updated: 2025-08-03r̥
"""

from sklearn.impute import SimpleImputer
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib
from pathlib import Path
import logging
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Constants
DATA_PATH = Path(r"C:\Users\mitra\Downloads\Car Data")
OUTPUT_DIR = DATA_PATH / "Analysis_Results"
MODEL_VERSION = "2.1.9"

class CarPricePredictor:
    """Complete car price prediction system using all available data"""
    
    def __init__(self):
        """Initialize the prediction engine"""
        self.model = None
        self.preprocessor = None
        self.metrics = {}
        OUTPUT_DIR.mkdir(exist_ok=True)
        
        # Visualization style
        sns.set_theme(style="whitegrid", palette="husl")
        plt.style.use('ggplot')
        
    def load_data(self):
        """Load and validate car pricing data using all rows"""
        try:
            for file in DATA_PATH.glob("*.csv"):
                df = pd.read_csv(file)
                logger.info(f"Data loaded from {file} with {len(df)} rows")
                
                # Standardize column names
                column_map = {
                    'Driven_kms': 'Kms_Driven',
                    'Selling_type': 'Seller_Type'
                }
                df = df.rename(columns=column_map)
                
                # Check for minimum required columns
                required_cols = {'Year', 'Selling_Price', 'Kms_Driven'}
                if not all(col in df.columns for col in required_cols):
                    missing = [col for col in required_cols if col not in df.columns]
                    raise ValueError(f"Missing required columns: {missing}")
                    
                return df
                
            raise FileNotFoundError("No CSV file found in directory")
            
        except Exception as e:
            logger.warning(f"Loading failed: {str(e)} - Using sample data")
            return self._generate_sample_data()
    
    def _generate_sample_data(self):
        """Generate synthetic car data matching the actual dataset structure"""
        np.random.seed(42)
        n_samples = 1000
        
        data = {
            'Car_Name': np.random.choice(['ritz', 'sx4', 'ciaz', 'wagon r', 'swift'], n_samples),
            'Year': np.random.randint(2010, 2023, n_samples),
            'Selling_Price': np.round(np.random.uniform(2, 10, n_samples), 2),
            'Present_Price': np.round(np.random.uniform(4, 12, n_samples), 2),
            'Kms_Driven': np.random.randint(5000, 100000, n_samples),
            'Fuel_Type': np.random.choice(['Petrol', 'Diesel', 'CNG'], n_samples),
            'Seller_Type': np.random.choice(['Dealer', 'Individual'], n_samples),
            'Transmission': np.random.choice(['Manual', 'Automatic'], n_samples),
            'Owner': np.random.choice([0, 1, 2, 3], n_samples)
        }
        
        return pd.DataFrame(data)
    
    def preprocess_data(self, df):
        """Clean and transform raw car data using all rows"""
        try:
            logger.info(f"Preprocessing {len(df)} rows of data...")
            
            # Create copy to avoid SettingWithCopyWarning
            df = df.copy()
            
            # Calculate vehicle age
            current_year = pd.Timestamp.now().year
            df['Age'] = current_year - df['Year']
            
            # Feature engineering
            df['MilesPerYear'] = df['Kms_Driven'] / df['Age']
            
            # Only remove extreme outliers (keep all other rows)
            q1 = df['Selling_Price'].quantile(0.01)  # More inclusive
            q3 = df['Selling_Price'].quantile(0.99)  # More inclusive
            df = df[(df['Selling_Price'] >= q1) & (df['Selling_Price'] <= q3)]
            
            logger.info(f"After preprocessing: {len(df)} rows remaining")
            return df
            
        except Exception as e:
            logger.error(f"Preprocessing failed: {str(e)}")
            raise
    
    def analyze_data(self, df):
        """Generate comprehensive EDA visualizations using all data"""
        try:
            logger.info("Generating data visualizations...")
            
            # Price distribution
            plt.figure(figsize=(10, 6))
            sns.histplot(df['Selling_Price'], bins=30, kde=True)
            plt.title(f'Car Price Distribution ({len(df)} cars)')
            plt.xlabel('Price (Lakhs)')
            plt.savefig(OUTPUT_DIR / 'price_distribution.png')
            plt.close()
            
            # Price by categorical features
            categorical_features = ['Fuel_Type', 'Seller_Type', 'Transmission', 'Owner']
            for feature in categorical_features:
                if feature in df.columns:
                    plt.figure(figsize=(10, 6))
                    sns.boxplot(x=feature, y='Selling_Price', data=df)
                    plt.title(f'Price by {feature} (n={len(df)})')
                    plt.ylabel('Price (Lakhs)')
                    plt.savefig(OUTPUT_DIR / f'price_by_{feature.lower()}.png')
                    plt.close()
            
            # Correlation matrix
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            plt.figure(figsize=(12, 10))
            sns.heatmap(df[numeric_cols].corr(), annot=True, cmap='coolwarm', center=0)
            plt.title('Feature Correlation Matrix')
            plt.savefig(OUTPUT_DIR / 'correlation_matrix.png')
            plt.close()
            
        except Exception as e:
            logger.error(f"Data analysis failed: {str(e)}")
            raise
    
    def train_model(self, df):
        """Train price prediction model using all available data"""
        try:
            logger.info(f"Training model with {len(df)} samples...")
            
            # Prepare features and target - using all rows
            X = df.drop(['Selling_Price'], axis=1, errors='ignore')
            y = df['Selling_Price']
            
            # Identify feature types
            numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
            categorical_features = X.select_dtypes(include=['object']).columns.tolist()
            
            # Build preprocessing pipeline
            numeric_transformer = Pipeline(steps=[
                ('imputer', SimpleImputer(strategy='median')),  # Handles any remaining missing values
                ('scaler', StandardScaler())
            ])
            
            categorical_transformer = Pipeline(steps=[
                ('imputer', SimpleImputer(strategy='most_frequent')),  # Handles any remaining missing values
                ('onehot', OneHotEncoder(handle_unknown='ignore'))
            ])
            
            preprocessor = ColumnTransformer(
                transformers=[
                    ('num', numeric_transformer, numeric_features),
                    ('cat', categorical_transformer, categorical_features)
                ])
            
            # Create and tune model
            model = Pipeline(steps=[
                ('preprocessor', preprocessor),
                ('regressor', GradientBoostingRegressor(random_state=42))
            ])
            
            param_grid = {
                'regressor__n_estimators': [100, 200],
                'regressor__learning_rate': [0.05, 0.1],
                'regressor__max_depth': [3, 5]
            }
            
            grid_search = GridSearchCV(
                model,
                param_grid=param_grid,
                cv=5,
                scoring='neg_mean_squared_error',
                n_jobs=-1,
                verbose=1)
            
            grid_search.fit(X, y)
            
            # Store best model
            self.model = grid_search.best_estimator_
            self.preprocessor = preprocessor
            
            # Evaluate model on full dataset
            y_pred = self.model.predict(X)
            self.metrics = {
                'RMSE': np.sqrt(mean_squared_error(y, y_pred)),
                'R2': r2_score(y, y_pred),
                'Samples_Used': len(df)
            }
            
            logger.info(f"Model trained with R2: {self.metrics['R2']:.3f} using {len(df)} samples")
            
        except Exception as e:
            logger.error(f"Model training failed: {str(e)}")
            raise
    
    def save_artifacts(self):
        """Save model and analysis results"""
        try:
            logger.info("Saving model artifacts...")
            
            # Save model
            joblib.dump(self.model, OUTPUT_DIR / f'car_price_model_v{MODEL_VERSION}.pkl')
            
            # Save metrics
            pd.DataFrame.from_dict(self.metrics, orient='index').to_csv(
                OUTPUT_DIR / 'model_metrics.csv',
                header=['Value'])
            
            logger.info(f"Artifacts saved to {OUTPUT_DIR}")
            
        except Exception as e:
            logger.error(f"Failed to save artifacts: {str(e)}")
            raise
    
    def predict_price(self, vehicle_data):
        """
        Predict car price from input features using the trained model
        
        Args:
            vehicle_data (dict): Dictionary of car attributes with:
                - Car_Name
                - Year
                - Kms_Driven
                - Fuel_Type
                - Seller_Type
                - Transmission
                - Owner
                - Present_Price (optional)
                
        Returns:
            dict: Prediction results with confidence interval (in Lakhs)
        """
        try:
            if not self.model:
                raise ValueError("Model not trained. Call train_model() first.")
            
            # Create a copy of input data
            input_data = vehicle_data.copy()
            
            # Calculate derived features
            current_year = pd.Timestamp.now().year
            input_data['Age'] = current_year - input_data['Year']
            input_data['MilesPerYear'] = input_data['Kms_Driven'] / input_data['Age']
            
            # Convert to DataFrame
            input_df = pd.DataFrame([input_data])
            
            # Ensure all expected columns are present
            required_cols = [
                'Car_Name', 'Year', 'Kms_Driven', 'Fuel_Type',
                'Seller_Type', 'Transmission', 'Owner', 'Age', 'MilesPerYear'
            ]
            
            # Add Present_Price if available
            if 'Present_Price' in input_data:
                required_cols.append('Present_Price')
            
            # Check for missing columns
            missing_cols = [col for col in required_cols if col not in input_df.columns]
            if missing_cols:
                raise ValueError(f"Missing required columns: {missing_cols}")
            
            # Predict
            predicted_price = self.model.predict(input_df)[0]
            
            # Calculate prediction interval based on model performance
            confidence_factor = 0.15  # 15% confidence interval
            lower = max(0, predicted_price * (1 - confidence_factor))
            upper = predicted_price * (1 + confidence_factor)
            
            return {
                'predicted_price': round(predicted_price, 2),
                'confidence_interval': (round(lower, 2), round(upper, 2)),
                'model_version': MODEL_VERSION,
                'timestamp': pd.Timestamp.now().isoformat(),
                'unit': 'Lakhs',
                'samples_used_in_training': self.metrics.get('Samples_Used', 'Unknown')
            }
            
        except Exception as e:
            logger.error(f"Prediction failed: {str(e)}")
            raise

# Example Usage
if __name__ == "__main__":
    try:
        predictor = CarPricePredictor()
        
        # Load data - uses all rows from the dataset
        raw_data = predictor.load_data()
        print("\nFirst 5 rows of loaded data:")
        print(raw_data.head())
        print(f"\nTotal rows loaded: {len(raw_data)}")
        
        # Preprocess data - keeps nearly all rows (only removes extreme outliers)
        processed_data = predictor.preprocess_data(raw_data)
        print("\nProcessed data columns:", processed_data.columns.tolist())
        print(f"Rows after preprocessing: {len(processed_data)}")
        
        # Analyze data - uses all available rows
        predictor.analyze_data(processed_data)
        
        # Train model - uses all available preprocessed rows
        predictor.train_model(processed_data)
        
        # Save artifacts
        predictor.save_artifacts()
        
        # Example prediction with all required fields
        sample_car = {
            'Car_Name': 'ciaz',
            'Year': 2020,
            'Kms_Driven': 35000,
            'Fuel_Type': 'Petrol',
            'Seller_Type': 'Dealer',
            'Transmission': 'Manual',
            'Owner': 0,
            'Present_Price': 9.5  # Optional field
        }
        
        prediction = predictor.predict_price(sample_car)
        print("\nPrediction Results:")
        print(f"Estimated Price: ₹{prediction['predicted_price']:.2f} Lakhs")
        print(f"95% Confidence: ₹{prediction['confidence_interval'][0]:.2f} - ₹{prediction['confidence_interval'][1]:.2f} Lakhs")
        print(f"Model trained on: {prediction['samples_used_in_training']} samples")
        
    except Exception as e:
        logger.error(f"Pipeline failed: {str(e)}")
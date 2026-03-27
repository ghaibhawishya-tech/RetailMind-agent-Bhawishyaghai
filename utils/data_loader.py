import pandas as pd
import os
import logging

logger = logging.getLogger(__name__)

# Base directory paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
PRODUCTS_FILE = os.path.join(DATA_DIR, "Set-B retailmind_products.csv")
REVIEWS_FILE = os.path.join(DATA_DIR, "Set-B retailmind_reviews.csv")

class DataLoader:
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(DataLoader, cls).__new__(cls)
            cls._instance._load_data()
        return cls._instance

    def _load_data(self):
        """Loads and prepares the datasets."""
        try:
            self.products_df = pd.read_csv(PRODUCTS_FILE)
            self.reviews_df = pd.read_csv(REVIEWS_FILE)
            
            # Fill missing values if any
            self.products_df.fillna({
                "price": 0, "cost": 0, "stock_quantity": 0, "avg_daily_sales": 0,
                "return_rate": 0, "avg_rating": 0, "review_count": 0, "reorder_level": 0
            }, inplace=True)
            
            # Avoid divide by zero in calculations
            self.products_df['avg_daily_sales'] = self.products_df['avg_daily_sales'].apply(lambda x: x if x > 0 else 0.001)
            
        except Exception as e:
            logger.error(f"Error loading datasets: {e}")
            self.products_df = pd.DataFrame()
            self.reviews_df = pd.DataFrame()

    def get_products(self) -> pd.DataFrame:
        """Returns the products dataframe."""
        return self.products_df

    def get_reviews(self) -> pd.DataFrame:
        """Returns the reviews dataframe."""
        return self.reviews_df

# Global instance
data_loader = DataLoader()

def get_products_df():
    return data_loader.get_products()

def get_reviews_df():
    return data_loader.get_reviews()

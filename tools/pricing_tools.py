from langchain_core.tools import tool
from utils.data_loader import get_products_df

@tool
def get_pricing_analysis(product_id: str) -> dict:
    """Get pricing analysis for a specific product ID, calculating margins and financial health. Returns structured data."""
    df = get_products_df()
    product = df[df['product_id'] == product_id.upper()]
    
    if product.empty:
        return {"error": f"Product with ID {product_id} not found."}
        
    row = product.iloc[0]
    price = float(row['price'])
    cost = float(row['cost'])
    
    if price <= 0:
        return {"error": f"Invalid price data for {product_id}."}
        
    # Gross margin % = (price - cost) / price * 100
    gross_margin_pct = ((price - cost) / price) * 100
    
    is_low_margin = gross_margin_pct < 20.0
    
    # Price positioning based on category averages
    category = row['category']
    cat_df = df[df['category'] == category]
    avg_cat_price = float(cat_df['price'].mean()) if not cat_df.empty else price
    
    positioning = "Mid-Range"
    if price > avg_cat_price * 1.2:
        positioning = "Premium"
    elif price < avg_cat_price * 0.8:
        positioning = "Budget"
    
    return {
        "product_id": product_id.upper(),
        "product_name": row['product_name'],
        "price": round(price, 2),
        "cost": round(cost, 2),
        "gross_margin_pct": round(gross_margin_pct, 2),
        "price_positioning": positioning,
        "is_margin_below_20": is_low_margin
    }

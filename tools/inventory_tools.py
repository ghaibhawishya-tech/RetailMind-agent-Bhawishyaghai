from langchain_core.tools import tool
from utils.data_loader import get_products_df

@tool
def get_inventory_health(product_id: str) -> dict:
    """Get inventory health for a specific product ID including stock, sales, and days to stockout. Returns structured data."""
    df = get_products_df()
    product = df[df['product_id'] == product_id.upper()]
    
    if product.empty:
        return {"error": f"Product with ID {product_id} not found."}
        
    row = product.iloc[0]
    stock = float(row['stock_quantity'])
    avg_daily_sales = float(row['avg_daily_sales'])
    
    # Handle divide by zero safely (handled in data_loader, but we double check)
    if avg_daily_sales <= 0:
        avg_daily_sales = 0.001
        
    days_to_stockout = stock / avg_daily_sales
    
    status = "Healthy"
    if days_to_stockout < 7:
        status = "Critical"
    elif days_to_stockout <= 14:
        status = "Low"
        
    return {
        "product_id": product_id.upper(),
        "product_name": row['product_name'],
        "stock_quantity": int(stock),
        "avg_daily_sales": round(avg_daily_sales, 2),
        "days_to_stockout": round(days_to_stockout, 1),
        "status": status,
        "reorder_level": int(row['reorder_level'])
    }

@tool
def generate_restock_alert(threshold_days: int = 7) -> list:
    """Generate a list of products that need to be restocked within the specified threshold days. Returns structured list of dicts."""
    df = get_products_df()
    alerts = []
    
    for _, row in df.iterrows():
        stock = float(row['stock_quantity'])
        avg_daily_sales = float(row['avg_daily_sales']) if float(row['avg_daily_sales']) > 0 else 0.001
        days_to_stockout = stock / avg_daily_sales
        
        if days_to_stockout < threshold_days:
            revenue_at_risk = float(row['price']) * (avg_daily_sales * threshold_days)
            alerts.append({
                "product_id": row['product_id'],
                "product_name": row['product_name'],
                "stock_quantity": int(stock),
                "days_to_stockout": round(days_to_stockout, 1),
                "estimated_revenue_at_risk": round(revenue_at_risk, 2)
            })
            
    # Sort alerts by urgency (fewest days remaining first)
    alerts.sort(key=lambda x: x['days_to_stockout'])
    return alerts

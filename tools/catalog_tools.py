from langchain_core.tools import tool
from utils.data_loader import get_products_df

@tool
def search_products(query: str, category: str = None) -> list:
    """Search for products by name and optionally filter by category. Returns a list of matching product dictionaries."""
    df = get_products_df()
    
    # Simple text matching (case insensitive)
    matches = df[df['product_name'].str.contains(query, case=False, na=False)]
    
    if category and category.lower() != 'all':
        matches = matches[matches['category'].str.lower() == category.lower()]
        
    results = []
    # Limit to top 5
    for _, row in matches.head(5).iterrows():
        results.append({
            "product_id": row['product_id'],
            "product_name": row['product_name'],
            "category": row['category'],
            "price": float(row['price']),
            "stock": int(row['stock_quantity']),
            "rating": float(row['avg_rating'])
        })
        
    return results

@tool
def get_category_performance(category: str) -> dict:
    """Returns aggregated category-level metrics: total SKUs, average rating, average margin %, total stock units, number of low/critical stock items, and the top 3 revenue-generating products."""
    df = get_products_df()
    
    if category.lower() == 'all':
        cat_df = df
    else:
        cat_df = df[df['category'].str.lower() == category.lower()]
        if cat_df.empty:
             return {"error": f"Category {category} not found."}
             
    total_skus = len(cat_df)
    avg_rating = float(cat_df['avg_rating'].mean()) if not cat_df.empty else 0.0
    total_stock_units = int(cat_df['stock_quantity'].sum()) if not cat_df.empty else 0
    
    # Calculate low/critical stock items (days_to_stockout < 14)
    low_critical_count = 0
    for _, row in cat_df.iterrows():
        stock = float(row['stock_quantity'])
        sales = float(row['avg_daily_sales']) if float(row['avg_daily_sales']) > 0 else 0.001
        if (stock / sales) <= 14:
            low_critical_count += 1
    
    # Calculate average margin %
    valid_prices = cat_df[cat_df['price'] > 0]
    margins = (valid_prices['price'] - valid_prices['cost']) / valid_prices['price'] * 100
    avg_margin = margins.mean() if not margins.empty else 0
    
    # Top 3 revenue generating products: price * avg_daily_sales
    cat_df = cat_df.copy()
    cat_df['daily_revenue'] = cat_df['price'] * cat_df['avg_daily_sales']
    top_3_df = cat_df.sort_values(by='daily_revenue', ascending=False).head(3)
    
    top_3_products = []
    for _, row in top_3_df.iterrows():
        top_3_products.append({
            "product_id": row['product_id'],
            "product_name": row['product_name'],
            "daily_revenue": round(float(row['daily_revenue']), 2)
        })
    
    return {
        "category": category,
        "total_skus": total_skus,
        "average_rating": round(avg_rating, 2),
        "average_margin_pct": round(float(avg_margin), 2),
        "total_stock_units": total_stock_units,
        "low_critical_stock_count": low_critical_count,
        "top_3_revenue_products": top_3_products
    }

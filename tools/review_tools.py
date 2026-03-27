from langchain_core.tools import tool
from utils.data_loader import get_reviews_df, get_products_df
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
import os

@tool
def get_review_insights(product_id: str) -> dict:
    """Get review insights for a specific product ID, returning average ratings and recent summaries. Returns structured data."""
    reviews_df = get_reviews_df()
    products_df = get_products_df()
    
    product_reviews = reviews_df[reviews_df['product_id'] == product_id.upper()]
    product_info = products_df[products_df['product_id'] == product_id.upper()]
    
    if product_reviews.empty and product_info.empty:
        return {"error": f"Product with ID {product_id} not found."}
        
    avg_rating = 0.0
    review_count = 0
    if not product_info.empty:
        avg_rating = float(product_info.iloc[0]['avg_rating'])
        review_count = int(product_info.iloc[0]['review_count'])
    
    # Calculate directly from reviews if present
    if not product_reviews.empty:
        actual_avg = round(product_reviews['rating'].mean(), 2)
        actual_count = len(product_reviews)
    else:
        actual_avg = avg_rating
        actual_count = 0
        
    recent_reviews = []
    summary = "No reviews available to summarize."
    
    if not product_reviews.empty:
        # Sort by date descending and get top 5
        sorted_reviews = product_reviews.sort_values(by='review_date', ascending=False).head(5)
        for _, row in sorted_reviews.iterrows():
            recent_reviews.append({
                "rating": int(row['rating']),
                "title": row['review_title'],
                "text": row['review_text']
            })
            
        review_text_block = "\n".join([f"Rating: {r['rating']} - Title: {r['title']} - Text: {r['text']}" for r in recent_reviews])
        
        llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite-preview", temperature=0)
        try:
            summary_response = llm.invoke([
                HumanMessage(content=f"Analyze the following product reviews. Provide a 2-sentence sentiment summary, and then list the top 2 recurring themes (positive and negative):\n\n{review_text_block}")
            ])
            def extract_text(c):
                if isinstance(c, str): return c
                if isinstance(c, list): return "".join([p.get("text", "") if isinstance(p, dict) else str(p) for p in c])
                return str(c)
            summary = extract_text(summary_response.content).strip()
        except Exception as e:
            summary = f"Could not generate summary due to an error: {e}"
            
    return {
        "product_id": product_id.upper(),
        "total_reviews": review_count or actual_count,
        "average_rating": avg_rating or actual_avg,
        "review_summary": summary
    }

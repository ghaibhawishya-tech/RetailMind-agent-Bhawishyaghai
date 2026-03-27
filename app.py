import streamlit as st
import pandas as pd
from langchain_classic.memory import ConversationBufferMemory

from utils.data_loader import get_products_df, get_reviews_df
from agent import dispatch_query

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Retail Intelligence Assistant",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- CUSTOM CSS FOR HIGH-END MINIMAL AESTHETIC ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&display=swap');
    
    :root {
        --primary-color: #fafafa;
        --secondary-color: #a1a1aa;
        --bg-color: #09090b;
        --panel-bg: #09090b;
        --text-color: #fafafa;
        --border-color: #27272a;
        --accent: #e4e4e7;
    }
    
    .stApp {
        background-color: var(--bg-color);
        color: var(--text-color);
        font-family: 'Inter', -apple-system, sans-serif;
    }
    
    .chat-message {
        padding: 1.5rem 0;
        border-bottom: 1px solid var(--border-color);
        line-height: 1.6;
        font-size: 0.95rem;
        font-weight: 300;
    }
    
    .chat-user {
        color: var(--secondary-color);
    }
    
    .chat-assistant {
        color: var(--text-color);
    }
    
    /* Hide top header padding */
    .block-container {
        padding-top: 3rem;
        max-width: 900px;
    }
    
    /* Styling for the daily briefing panel */
    .briefing-panel {
        background: #121214;
        border: 1px solid var(--border-color);
        border-radius: 8px;
        padding: 2rem;
        margin-bottom: 3rem;
    }
    
    .briefing-header {
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: var(--secondary-color);
        margin-bottom: 1.5rem;
        font-weight: 500;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }

    .metric-card {
        background: transparent;
        border-bottom: 1px solid var(--border-color);
        padding: 1.2rem 0;
        margin-bottom: 0.5rem;
    }
    
    .metric-title {
        color: var(--secondary-color);
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        margin-bottom: 0.25rem;
    }
    
    .metric-value {
        font-size: 2rem;
        font-weight: 300;
        color: var(--text-color);
        letter-spacing: -0.02em;
    }
</style>
""", unsafe_allow_html=True)

# --- INITIALIZATION ---
def initialize_session_state():
    """Initialize session state variables."""
    if 'memory' not in st.session_state:
        st.session_state['memory'] = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
    if 'messages' not in st.session_state:
        st.session_state['messages'] = []
    if 'briefing_shown' not in st.session_state:
        st.session_state['briefing_shown'] = False
        
initialize_session_state()

# --- DATA HELPERS ---
@st.cache_data
def load_and_prep_data():
    pdf = get_products_df()
    rdf = get_reviews_df()
    return pdf, rdf

products_df, reviews_df = load_and_prep_data()

def get_filtered_metrics(category="All"):
    """Calculate key metrics based on selected category filter."""
    df = products_df if category == "All" else products_df[products_df['category'].str.lower() == category.lower()]
    if df.empty: return 0, 0, 0.0, 0.0
    total_skus = len(df)
    critical_count = 0
    valid_prices = df[df['price'] > 0]
    for _, row in df.iterrows():
        stock = float(row['stock_quantity'])
        sales = float(row['avg_daily_sales']) if float(row['avg_daily_sales']) > 0 else 0.001
        if (stock / sales) < 7:
            critical_count += 1
    avg_margin = 0.0
    if not valid_prices.empty:
        margin_series = (valid_prices['price'] - valid_prices['cost']) / valid_prices['price'] * 100
        avg_margin = margin_series.mean()
    avg_rating = df['avg_rating'].mean()
    return total_skus, critical_count, avg_margin, avg_rating

@st.cache_data(show_spinner="Generating intelligence briefing...")
def generate_daily_briefing():
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_core.messages import HumanMessage
    
    def extract_text(c):
        if isinstance(c, str): return c
        if isinstance(c, list): return "".join([p.get("text", "") if isinstance(p, dict) else str(p) for p in c])
        return str(c)
    
    llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite-preview", temperature=0)
    df = products_df

    # 1. Top 3 critical stock
    stock_calc = []
    for _, row in df.iterrows():
        stock = float(row['stock_quantity'])
        sales = float(row['avg_daily_sales']) if float(row['avg_daily_sales']) > 0 else 0.001
        price = float(row['price'])
        stock_calc.append({"name": row['product_name'], "days": stock/sales, "risk": price * (sales * 7)})
    stock_calc.sort(key=lambda x: x['days'])
    top_critical = stock_calc[:3]

    # 2. Worst rated product
    worst_product = df.sort_values(by='avg_rating', ascending=True).iloc[0]
    worst_reviews = reviews_df[reviews_df['product_id'] == worst_product['product_id']]
    try:
        review_text = "\n".join(worst_reviews['review_text'].dropna().astype(str).tolist())
        summary_resp = llm.invoke([HumanMessage(content=f"One short sentence on why customers dislike this product:\n{review_text[:2000]}")])
        reason = extract_text(summary_resp.content).strip()
    except: reason = "Consistent quality issues reported."

    # 3. Lowest margin
    valid_prices = df[df['price'] > 0].copy()
    valid_prices['margin_pct'] = ((valid_prices['price'] - valid_prices['cost']) / valid_prices['price']) * 100
    low_margin_df = valid_prices[valid_prices['margin_pct'] < 25]
    lowest_margin_item, suggested_action = None, "N/A"
    if not low_margin_df.empty:
        lowest_margin_item = low_margin_df.sort_values(by='margin_pct', ascending=True).iloc[0]
        try:
            action_resp = llm.invoke([HumanMessage(content=f"Suggest one action to fix low margin on '{lowest_margin_item['product_name']}'. One sentence.")])
            suggested_action = extract_text(action_resp.content).strip()
        except: suggested_action = "Review supplier costs."

    # 4. Recommendations
    valid_prices['potential'] = valid_prices['margin_pct'] * (valid_prices['avg_daily_sales'] * 30)
    recommendations = valid_prices.sort_values(by='potential', ascending=False).head(3).to_dict('records')
    
    return top_critical, worst_product, reason, lowest_margin_item, suggested_action, recommendations

# --- SIDEBAR UI ---
with st.sidebar:
    st.markdown("### 🏷️ Category Filter")
    selected_category = st.selectbox("Select Category", ["All"] + list(products_df['category'].unique()))
    st.markdown("---")
    st.markdown("### 📊 Catalog Summary")
    total_skus, critical_count, avg_margin, avg_rating = get_filtered_metrics(selected_category)
    st.markdown(f'<div class="metric-card"><div class="metric-title">Total SKUs</div><div class="metric-value">{total_skus}</div></div>', unsafe_allow_html=True)
    st.markdown(f'<div class="metric-card"><div class="metric-title">Critical Stock</div><div class="metric-value" style="color:#ef4444;">{critical_count}</div></div>', unsafe_allow_html=True)
    st.markdown(f'<div class="metric-card"><div class="metric-title">Avg Margin</div><div class="metric-value" style="color:{"#ef4444" if avg_margin < 25 else "#10b981"};">{avg_margin:.1f}%</div></div>', unsafe_allow_html=True)
    st.markdown(f'<div class="metric-card"><div class="metric-title">Avg Rating</div><div class="metric-value" style="color:#f59e0b;">⭐ {avg_rating:.1f}</div></div>', unsafe_allow_html=True)
    st.markdown("---")
    if st.button("🧹 Clear Chat & Reset", use_container_width=True):
        st.session_state['memory'].clear()
        st.session_state['messages'] = []
        st.session_state['briefing_shown'] = False
        st.rerun()

# --- MAIN ÁREA ---
st.title("🛍️ Retail Intelligence Assistant")
st.markdown("Ask about inventory, pricing, reviews, or catalog performance.")

if not st.session_state['briefing_shown']:
    tc, wp, rsn, lmi, act, recs = generate_daily_briefing()
    st.markdown(f"""
    <div class="briefing-panel">
        <div class="briefing-header">Intelligence Briefing</div>
        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 1.5rem;">
            <div><div style="color:#a1a1aa; font-size:0.7rem; text-transform:uppercase; margin-bottom:0.5rem;">Inventory Risk</div>
                <ul style="padding-left:1rem; font-size:0.8rem; font-weight:300;">
                    {"".join([f"<li>{i['name']} ({i['days']:.1f}d)</li>" for i in tc])}
                </ul>
            </div>
            <div><div style="color:#a1a1aa; font-size:0.7rem; text-transform:uppercase; margin-bottom:0.5rem;">Quality Signal</div>
                <div style="font-size:0.8rem; font-weight:300;">{wp['product_name']} ({wp['avg_rating']}⭐)<br><span style="color:#a1a1aa;">{rsn}</span></div>
            </div>
            <div><div style="color:#a1a1aa; font-size:0.7rem; text-transform:uppercase; margin-bottom:0.5rem;">Pricing Strategy</div>
                <div style="font-size:0.8rem; font-weight:300;">{f"{lmi['product_name']} ({lmi['margin_pct']:.1f}%)<br><span style='color:#a1a1aa;'>{act}</span>" if lmi is not None else "Healthy margins across catalog."}</div>
            </div>
            <div><div style="color:#a1a1aa; font-size:0.7rem; text-transform:uppercase; margin-bottom:0.5rem;">Top Recommendations</div>
                <ul style="padding-left:1rem; font-size:0.8rem; font-weight:300;">
                    {"".join([f"<li>{i['product_name']} ({i['margin_pct']:.1f}%)</li>" for i in recs])}
                </ul>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.session_state['briefing_shown'] = True

# --- CHAT ---
chat_container = st.container()
with chat_container:
    for msg in st.session_state['messages']:
        role = msg["role"]
        label = msg.get("label", "")
        with st.chat_message(role):
            if label:
                st.caption(f"CATEGORY: {label}")
            st.markdown(msg["content"])

if prompt := st.chat_input("Ask about stock, prices, or reviews..."):
    st.session_state['messages'].append({"role": "user", "content": prompt})
    with st.spinner("Analyzing..."):
        try:
            label, answer = dispatch_query(prompt, st.session_state['memory'])
            st.session_state['messages'].append({"role": "assistant", "content": answer, "label": label})
        except Exception as e:
            st.session_state['messages'].append({"role": "assistant", "content": f"Error: {e}", "label": "ERROR"})
    st.rerun()

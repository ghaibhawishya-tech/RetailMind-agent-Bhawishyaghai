from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_classic.memory import ConversationBufferMemory
from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.messages import SystemMessage

from tools.inventory_tools import get_inventory_health, generate_restock_alert
from tools.pricing_tools import get_pricing_analysis
from tools.review_tools import get_review_insights
from tools.catalog_tools import search_products, get_category_performance

import os
from dotenv import load_dotenv

load_dotenv()

# Set up the LLM
llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite-preview", temperature=0)

def extract_text(content):
    if isinstance(content, str): return content
    if isinstance(content, list): return "".join([part.get("text", "") if isinstance(part, dict) else str(part) for part in content])
    return str(content)

ROUTE_TOOLS = {
    "INVENTORY": [get_inventory_health, generate_restock_alert],
    "PRICING": [get_pricing_analysis],
    "REVIEWS": [get_review_insights],
    "CATALOG": [search_products, get_category_performance],
    "GENERAL": [],
    "OUT_OF_SCOPE": []
}

ROUTE_INSTRUCTIONS = {
    "INVENTORY": "Call get_inventory_health() or generate_restock_alert(). Summarise results with urgency labels.",
    "PRICING": "Call get_pricing_analysis(). Highlight low-margin items. Suggest pricing action if margin < 20%.",
    "REVIEWS": "Call get_review_insights(). Present sentiment summary and key themes clearly.",
    "CATALOG": "Call search_products() or get_category_performance(). Return formatted catalog view.",
    "GENERAL": "Respond using LLM knowledge. Use conversation memory if a prior data context exists.",
    "OUT_OF_SCOPE": "POLITELY REFUSE the request. State that your expertise is strictly limited to Retail Intelligence and provided datasets."
}

ROUTER_PROMPT = """
You are a routing assistant for a Retail Intelligence system.
Given a user's query, classify it STRICTLY into exactly ONE of the following tags:
- INVENTORY: About stock levels, stockout risk, restock needs, or how long inventory will last.
- PRICING: About margins, pricing tiers, profitability, cost efficiency, or pricing vs competitors.
- REVIEWS: About customer feedback, ratings, complaints, what customers are saying, sentiment.
- CATALOG: About product search, category overviews, top performers, or broad catalog discovery.
- GENERAL: Greetings, retail industry context, or meta questions about your capabilities.
- OUT_OF_SCOPE: All other questions (personal advice, unrelated news, coding, politics, etc.).

Output ONLY the exact label name, nothing else. No punctuation, no extra words.
"""

def route_query(query: str) -> str:
    """Classifies the query into one of the 5 allowed categories."""
    response = llm.invoke([
        SystemMessage(content=ROUTER_PROMPT),
        ("human", query)
    ])
    label = extract_text(response.content).strip().upper()
    valid_labels = ["INVENTORY", "PRICING", "REVIEWS", "CATALOG", "GENERAL", "OUT_OF_SCOPE"]
    
    # Fallback if LLM hallucinations
    if label not in valid_labels:
        for valid in valid_labels:
            if valid in label:
                return valid
        return "GENERAL"
    return label

def dispatch_query(query: str, memory: ConversationBufferMemory) -> tuple[str, str]:
    label = route_query(query)
    
    tools = ROUTE_TOOLS.get(label, [])
    instruction = ROUTE_INSTRUCTIONS.get(label, ROUTE_INSTRUCTIONS["GENERAL"])
    
    AGENT_SYS_PROMPT = f"""
You are a helpful Retail Intelligence Assistant.
Current query type: {label}
Your imperative instruction for this query: {instruction}

You have access to the following dataset schemas conceptually through your tools:
Products: product_id, product_name, category, price, cost, stock_quantity, avg_daily_sales, return_rate, avg_rating, review_count, reorder_level
Reviews: review_id, product_id, reviewer_name, rating, review_title, review_text

IMPORTANT: 
- For any data-related question, rely exclusively on your tools.
- Do not hallucinate product IDs or data.
"""

    if len(tools) > 0:
        prompt = ChatPromptTemplate.from_messages([
            ("system", AGENT_SYS_PROMPT),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ])
        
        agent = create_tool_calling_agent(llm, tools, prompt)
        executor = AgentExecutor(
            agent=agent,
            tools=tools,
            memory=memory,
            verbose=True
        )
        response = executor.invoke({"input": query})
        return label, extract_text(response["output"])
    elif label == "OUT_OF_SCOPE":
        # Hard Refusal for Out of Scope
        msg = "I'm sorry, but I can only assist with Retail Intelligence queries (Inventory, Pricing, Reviews, and Catalog). This request is outside my specialized scope."
        memory.save_context({"input": query}, {"output": msg})
        return label, msg
    else:
        # GENERAL Handler
        prompt = ChatPromptTemplate.from_messages([
            ("system", AGENT_SYS_PROMPT),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}")
        ])
        chain = prompt | llm
        
        # Manually extract chat history
        variables = memory.load_memory_variables({})
        chat_history = variables.get("chat_history", [])
        
        response = chain.invoke({"input": query, "chat_history": chat_history})
        # Save context to memory manually since we're not using AgentExecutor here
        output_text = extract_text(response.content)
        memory.save_context({"input": query}, {"output": output_text})
        return label, output_text

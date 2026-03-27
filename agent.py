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
llm = ChatGoogleGenerativeAI(model="gemini-3.1-pro-preview", temperature=0)

ROUTE_TOOLS = {
    "INVENTORY": [get_inventory_health, generate_restock_alert],
    "PRICING": [get_pricing_analysis],
    "REVIEWS": [get_review_insights],
    "CATALOG": [search_products, get_category_performance],
    "GENERAL": []
}

ROUTE_INSTRUCTIONS = {
    "INVENTORY": "Call get_inventory_health() or generate_restock_alert(). Summarise results with urgency labels.",
    "PRICING": "Call get_pricing_analysis(). Highlight low-margin items. Suggest pricing action if margin < 20%.",
    "REVIEWS": "Call get_review_insights(). Present sentiment summary and key themes clearly.",
    "CATALOG": "Call search_products() or get_category_performance(). Return formatted catalog view.",
    "GENERAL": "Respond using LLM knowledge. Use conversation memory if a prior data context exists."
}

ROUTER_PROMPT = """
You are a routing assistant for a Retail Intelligence system.
Given a user's query, classify it STRICTLY into exactly ONE of the following tags:
- INVENTORY: About stock levels, stockout risk, restock needs, or how long inventory will last.
- PRICING: About margins, pricing tiers, profitability, cost efficiency, or pricing vs competitors.
- REVIEWS: About customer feedback, ratings, complaints, what customers are saying, sentiment.
- CATALOG: About product search, category overviews, top performers, or broad catalog discovery.
- GENERAL: Greetings, meta questions about the agent, general retail knowledge not in the data.

Output ONLY the exact label name, nothing else. No punctuation, no extra words.
"""

def route_query(query: str) -> str:
    """Classifies the query into one of the 5 allowed categories."""
    response = llm.invoke([
        SystemMessage(content=ROUTER_PROMPT),
        ("human", query)
    ])
    label = response.content.strip().upper()
    valid_labels = ["INVENTORY", "PRICING", "REVIEWS", "CATALOG", "GENERAL"]
    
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
        return label, response["output"]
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
        memory.save_context({"input": query}, {"output": response.content})
        
        return label, response.content

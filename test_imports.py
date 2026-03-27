
try:
    from langchain.agents import AgentExecutor
    print("AgentExecutor found in langchain.agents")
except ImportError:
    print("AgentExecutor NOT found in langchain.agents")

try:
    from langchain_classic.agents import AgentExecutor
    print("AgentExecutor found in langchain_classic.agents")
except ImportError:
    print("AgentExecutor NOT found in langchain_classic.agents")

try:
    from langchain.agents import create_tool_calling_agent
    print("create_tool_calling_agent found in langchain.agents")
except ImportError:
    print("create_tool_calling_agent NOT found in langchain.agents")

try:
    from langchain_classic.agents import create_tool_calling_agent
    print("create_tool_calling_agent found in langchain_classic.agents")
except ImportError:
    print("create_tool_calling_agent NOT found in langchain_classic.agents")

try:
    from langchain_classic.memory import ConversationBufferMemory
    print("ConversationBufferMemory found in langchain_classic.memory")
except ImportError:
    print("ConversationBufferMemory NOT found in langchain_classic.memory")

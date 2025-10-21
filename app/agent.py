import json
import operator
from typing import TypedDict, Annotated, Sequence

from dotenv import load_dotenv
from langchain_community.tools import PolygonLastQuote, PolygonTickerNews, PolygonFinancials, PolygonAggregates
from langchain_community.utilities.polygon import PolygonAPIWrapper
from langchain_core.messages import BaseMessage
from langchain_core.messages import FunctionMessage
from langchain_core.utils.function_calling import convert_to_openai_function
from langchain_openai.chat_models import ChatOpenAI
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolExecutor
from langgraph.prebuilt import ToolInvocation

from app.tools import discounted_cash_flow, owner_earnings, roic, roe

load_dotenv()

model = ChatOpenAI(model="gpt-4-0125-preview" , streaming = True)

#create the tools
polygon = PolygonAPIWrapper()

integration_tools = [
    PolygonLastQuote(api_wrapper=polygon) , 
    PolygonTickerNews(api_wrapper=polygon) , 
    PolygonFinancials(api_wrapper=polygon) , 
    PolygonAggregates(api_wrapper=polygon) , 
]

local_tools = [discounted_cash_flow , roe , roic , owner_earnings]

tools = integration_tools + local_tools

tool_executor = ToolExecutor(tools)

functions = [convert_to_openai_function(t) for t in tools]

model = model.bind_functions(functions)

class AgentState(TypedDict):
    messages : Annotated[Sequence[BaseMessage], operator.add]

def should_continue(state) : 
    messages = state["messages"]
    last_message = messages[-1]

    if "function_call" not in last_message.additional_kwargs : 
        return "end"
    else : 
        return "continue"
    
def call_model(state) : 
    messages = state['messages']
    response = model.invoke(messages)

    return {"messages" : [response]}

def call_tool(state) : 
    messages = state["messages"]
    last_message = messages[-1]

    action = ToolInvocation(
        tool = last_message.additional_kwargs["function_call"]["name"] ,
        tool_input = json.loads(last_message.additional_kwargs["function_call"]["arguments"]))
    
    response = tool_executor.invoke(action)
    function_message = FunctionMessage(content = str(response) , name = action.tool)

    return {"messages" : [function_message]}

#Define a new graph
workflow = StateGraph(AgentState)

#Define the two nodes we will cycle between
workflow.add_node("agent" , call_model)
workflow.add_node("action" , call_tool)

workflow.set_entry_point("agent")

workflow.add_conditional_edges(
    "agent" , should_continue , {"continue" : "action" , "end" : END}
)

workflow.add_edge('action' , 'agent')

agent = workflow.compile()



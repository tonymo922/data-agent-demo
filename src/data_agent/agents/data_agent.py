import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils.llm_pick import pick_llm
from utils.etl_tools import ETLTools
from Models.schema import RouterSchema, DataAgentSchema
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import StateGraph, START, END
from langchain.tools import tool
from langchain_anthropic import ChatAnthropic
from agents.etl_analyst import etl_analyst
from agents.sql_analyst import sql_analyst


llm = pick_llm("low")

llm_router = llm.with_structured_output(RouterSchema)


# ---------------------------- DATA AGENT GRAPH ---------------------------- #


def rewrite_node(state:DataAgentSchema):
    """
    Uses the chat history to turn a follow-up into a complete question.
    Example: "And in Vancouver?" -> "How many users are in Vancouver?"
    """

    question = state.messages[-1].content

    # First question of the chat: there is no history to use
    if len(state.messages) == 1:
        return {"standalone_question": question}

    # Only the last 10 earlier messages, to keep the prompt small
    history = "\n".join(f"{m.type}: {m.content}" for m in state.messages[-11:-1])

    prompt = f"""
    Rewrite the latest user message so it can be understood without the chat history.
    Keep its meaning, and keep file paths and URLs exactly as written. If it is already
    complete, return it unchanged. Do not answer it. Return only the rewritten message.

    Chat history:
    {history}

    Latest user message: {question}
    """

    return {"standalone_question": llm.invoke(prompt).content}


def router_node(state:DataAgentSchema):

    message = state.standalone_question

    route_response_dict = llm_router.invoke(message).model_dump()

    route_response = route_response_dict['answer']

    # Return only what changed
    return {"route_response": route_response}

def etl_node(state:DataAgentSchema):

    message = state.standalone_question

    response = etl_analyst.invoke(
             {"messages":[HumanMessage(content=f"""
            {message}
    """)]}
        ) 

    # response is the ETL agent's whole state; keep only its final message
    # Clear the SQL so chat memory does not show a query from an earlier question
    return {
        "messages": [response["messages"][-1]],
        "generated_sql_query": ""
    }

def sql_node(state:DataAgentSchema):

    message = state.standalone_question

    input_schema = {
        "messages": [],
        "user_question": f"{message}",
        "curated_ques": "",
        "prompt_query_context": "",
        "generated_sql_query": "",
        "is_safe": "No",
        "comments": "",
        "sql_query_execution_result": "",
        "final_answer": ""
    }

    response = sql_analyst.invoke(input_schema)

    # response is the SQL agent's whole state; keep only its final answer
    # (plus the generated SQL, so it can be checked)
    return {
        "messages": [AIMessage(content=response["final_answer"])],
        "generated_sql_query": response["generated_sql_query"]
    }




data_agent_graph = StateGraph(DataAgentSchema)

data_agent_graph.add_node("rewrite_node", rewrite_node)
data_agent_graph.add_node("router_node", router_node)
data_agent_graph.add_node("etl_node", etl_node)
data_agent_graph.add_node("sql_node", sql_node)

data_agent_graph.add_edge(START, "rewrite_node")
data_agent_graph.add_edge("rewrite_node", "router_node")

def route_edge(state: DataAgentSchema) -> str:
    if state.route_response == "sql":
        return "sql_node"
    elif state.route_response == "etl":
        return "etl_node"
    else:
        raise ValueError(f"Invalid route response: {state.route_response}")


data_agent_graph.add_conditional_edges("router_node", route_edge,
                                      {
                                          "sql_node": "sql_node",
                                          "etl_node": "etl_node"
                                      })

data_agent_graph.add_edge("sql_node", END)
data_agent_graph.add_edge("etl_node", END)

data_agent = data_agent_graph.compile()


if __name__ == "__main__":

    # Optional
    img = data_agent.get_graph().draw_mermaid_png()
    with open("data_agent_graph.png", "wb") as f:
        f.write(img)

    response = data_agent.invoke(
        {"messages":[HumanMessage(content="I want to extract the data from the API endpoint 'https://pokeapi.co/api/v2/pokemon' and save it to data/extract folder in the csv folder")],
         "route_response": ""}
    )

    print(response)
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from agents.data_agent import data_agent_graph

# The checkpointer saves the state after each step, which gives the chat its memory.
# It is kept in RAM, so the memory is lost when the program closes.
chatbot = data_agent_graph.compile(checkpointer=InMemorySaver())

# Runs with the same thread_id share one conversation
config = {"configurable": {"thread_id": "chat-1"}}


def main():
    print("Data Agent ready. Type 'exit' to quit.")

    while True:
        question = input("\nYou: ").strip()

        if question.lower() in ("exit", "quit"):
            break
        if not question:
            continue

        try:
            # Send only the new message; the checkpointer supplies the earlier ones
            response = chatbot.invoke({
                "messages": [HumanMessage(content=question)],
                "route_response": ""
            }, config)
            print("\nAgent:", response["messages"][-1].content)

            # Show the query so the answer can be checked (empty for ETL requests)
            if response["generated_sql_query"]:
                print("\nGenerated SQL:\n" + response["generated_sql_query"])
        except Exception as e:
            print("\nSomething went wrong:", e)


if __name__ == "__main__":
    main()

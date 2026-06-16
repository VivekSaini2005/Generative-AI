from typing_extensions import TypedDict
from typing import Annotated
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os

load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")


# Create LLM class
llm = ChatGoogleGenerativeAI(
    model= "gemini-3-flash-preview",
    temperature=1.0,
    max_retries=2,
    google_api_key=api_key,
)

class State(TypedDict):
    messages: Annotated[list,add_messages]


def chatbot(state: State):
    response = llm.invoke(state.get("messages"))
    return {"messages": [response]}

graph_builder = StateGraph(State)


graph_builder.add_node("chatbot",chatbot)    # add_node("name of the node", function that will be called when this node is executed)

graph_builder.add_edge(START, "chatbot")   # add_edge("from node", "to node")
graph_builder.add_edge("chatbot", END)

# (Start) --> (chatbot) --> (End)

graph = graph_builder.compile()   # compile the graph to get the final graph object that can be executed

def compile_graph_with_checkpointer(checkpointer): # this function is used to compile the graph with the checkpointer, it takes the checkpointer as an argument and returns the compiled graph with the checkpointer integrated, you can use this function to compile the graph with any checkpointer you want, in this case we are using MongoDBSaver as the checkpointer
    return graph_builder.compile(checkpointer=checkpointer) # when we compile the graph with the checkpointer, it will automatically save the state of the graph execution at each node to the checkpointer, so that we can later retrieve the state of the graph execution from the checkpointer and continue the execution from where it left off, this is useful in case of any failure or interruption during the graph execution, we can simply retrieve the last saved state from the checkpointer and continue the execution from there without losing any progress.

from langgraph.checkpoint.mongodb import MongoDBSaver 
DB_URI = "mongodb://admin:admin@localhost:27017"     # format of the DB_URI is "mongodb://username:password@host:port", in this case we are using the default username and password for MongoDB and the default host and port for MongoDB, you can change it according to your MongoDB configuration
with MongoDBSaver.from_conn_string(DB_URI) as checkpointer:
    graph_with_checkpointer = compile_graph_with_checkpointer(checkpointer=checkpointer)

    config = {
            "configurable": {
                "thread_id": "1" # if id change data will be different in checkpointer, you can use any unique identifier for the thread_id, it can be user_id or any other identifier that you want to use to identify the execution thread in the checkpointer
            }
        }


    for chunk in graph_with_checkpointer.stream(
        State({"messages": ["I am exhaust today"]}),
        config,
        stream_mode="values"
    ):
        chunk["messages"][-1].pretty_print()   # this will print the response from the chatbot node in a pretty format, you can also print the entire chunk to see the state of the graph execution at each step, the chunk will contain the state of the graph execution at each node, along with the metadata and other information related to the execution, you can use this information for debugging and monitoring the graph execution.    
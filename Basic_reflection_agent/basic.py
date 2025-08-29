from typing import List, Sequence
from chains import generation_chain, reflection_chain
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from dotenv import load_dotenv
from langgraph.graph import END, MessageGraph


load_dotenv()

GENERATE = "generate"
REFLECT = "reflect"

graph = MessageGraph()

def generate_node(state):  #state is a list of messages, it tracks all the messages in the convo.
                           #Each time a message is added, it is appended to the list
    response = generation_chain.invoke({"messages": state})
    return AIMessage(content=response)

def reflect_node(state):
    response = reflection_chain.invoke({
        "messages":state
    })
    return HumanMessage(content=response)


graph.add_node(GENERATE, generate_node)
graph.add_node(REFLECT, reflect_node)
graph.set_entry_point(GENERATE)


def should_continue(state):
    if len(state) > 4:
        return END
    else:
        return REFLECT

graph.add_conditional_edges(GENERATE,should_continue)
graph.add_edge(REFLECT, GENERATE)

app = graph.compile()
print(app.get_graph().draw_mermaid())

app.get_graph().print_ascii()

response = app.invoke(HumanMessage(content="Write a tweet about the latest AI trends"))

print(response)

"""
The system is different for eah of the chains, when we execute the graph,
the user's message first goes to the generate node, 
where it is passed to the state variable whic is a list of messages.

Then generate node invokes the generation_chain with the state variable as input.
This input is passed to the llm as human message, and the llm generates a response.
This response is again appended to state variable by the node and then passes to the next node (reflect node).

"""
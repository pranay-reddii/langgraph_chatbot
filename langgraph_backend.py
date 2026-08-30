from langgraph.graph import StateGraph , START , END
from langgraph.checkpoint.memory import InMemorySaver
from dotenv import load_dotenv
from typing import TypedDict , Annotated , Literal
from langgraph.graph.message import add_messages
from langchain_groq import ChatGroq
from langchain_core.messages import BaseMessage , HumanMessage

load_dotenv()


llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)


class ChatState(TypedDict):
    messages : Annotated[list[BaseMessage],add_messages]


def chat_node(state : ChatState):

    messages = state['messages']

    response = llm.invoke(messages)

    return {'messages': response}


checkpointer = InMemorySaver()

graph=StateGraph(ChatState)

graph.add_node('chat_node', chat_node)
graph.add_edge(START,"chat_node")
graph.add_edge("chat_node" , END)

chatbot=graph.compile(checkpointer=checkpointer)



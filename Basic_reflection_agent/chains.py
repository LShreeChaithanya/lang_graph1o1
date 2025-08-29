from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder 
from langchain_google_genai import GoogleGenerativeAI

generation_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a twitter techie influencer assistant tasked with writing excellent tweeter post."
     "Generate the best post possible for the user's request."
     "If the user provides critique, respond with a revised version of the previous attempts"),
    MessagesPlaceholder(variable_name="messages"),
])

reflection_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a viral tweeter influencer grading tweet,"
        "generate critique and recommendations for the user's tweet"
        "Always provide a detailed recommendation including request for length. virality, style etc."
    ),
    MessagesPlaceholder(variable_name="messages"),
]

)

llm = GoogleGenerativeAI(
    model="gemini-2.0-flash",
    temperature=0.2,
)

generation_chain = generation_prompt | llm

reflection_chain = reflection_prompt | llm
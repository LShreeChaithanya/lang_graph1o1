from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.tools import TavilySearchResults
from langchain.agents import initialize_agent, tool
import datetime
from  dotenv import load_dotenv

load_dotenv()

llm = ChatGoogleGenerativeAI(model = "gemini-2.0-flash")

search_tool = TavilySearchResults(search_depth = "basic", max_results = 2, include_raw_content = True)

@tool # The "@tool" decorator provides informstion to the langchain that the function is a tool that LLM can use.
def get_current_date(format: str = "%Y-%m-%d"):
    """Get the current date in YYYY-MM-DD format."""
    current_time = datetime.datetime.now()
    formatted_time = current_time.strftime(format)
    return formatted_time

tools = [search_tool, get_current_date]

agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent="zero-shot-react-description", #Zero-Shot Means it will not use any previous context, it will only use the description of the tool.
    verbose=True,
)

'''The LLM basically streams the data into the tools, as soon as the parameter AKA the data fro the LLM is passed to the tool, the control 
i.e, execution is passed to the langchain it then runs the tool, returns the result, then the flow again shifts to the LLM.'''

agent.invoke("Tell me what is today's date and whats the date from 7 days from now")

'''ReACT Agent Prompt: 
Answer the following questions as best you can. You have access to the following tools:

{tools}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {input}
Thought:{agent_scratchpad}
This is the prompt that initialize_agent() uses under the hood, each time the agent is called 
for each iteration, the {agent_scratchpad} is updated with the new information (this  is context/information of previous
iterations) and passed to the LLM. The tool name is mentioned in such a format that LLM can understand.'''

'''There is no current war between India and Pakistan. I should search for recent news and tensions between the two countries to provide an accurate answer.
Action: tavily_search_results_json
Action Input: "India Pakistan tensions news"
Observation: [{'title': 'India-Pakistan Ceasefire News Live: Rahul Gandhi writes ... - India Today', 
'url': 'https://www.indiatoday.in/india/story/pakistan-violates-ceasefire-live-updates-india-pak-tension-conflict-breach-news-drone-attack-missile-blackout-operation-sindoor-pahalgam-terror-attack-2722944-2025-05-11','''

'''Thoughts:Thought:Based on the search results, here's a summary of the recent news regarding India-Pakistan relations:

*   **Ceasefire:** India and Pakistan agreed to a ceasefire on or around May 10-11, 2025, after heightened tensions and cross-border attacks. The ceasefire was reportedly mediated by the United States.
*   **Operation Sindoor:** Prior to the ceasefire, India launched "Operation Sindoor," targeting terrorist camps in Pakistan and Pakistan-occupied Kashmir, in response to a terror attack in Pahalgam that killed 26 people on April 22.
*   **Violations and Accusations:** Both countries have accused each other of violating the ceasefire agreement shortly after it was established, with reports of drone sightings and shelling.
*   **Other Measures:** Despite the ceasefire, India has stated that the Indus Waters Treaty will remain in abeyance, and visa restrictions for Pakistani nationals will continue.
*   **International Involvement:** The United States, China, and Saudi Arabia have been involved in the situation, with the US mediating the ceasefire. China has urged both sides to remain calm.
*   **Tensions Remain:** Despite the ceasefire, underlying tensions and the potential for escalation remain a concern due to factors such as the Kashmir dispute, religious sentiments, and the possession of nuclear weapons by both countries.

It's important to note that the search results indicate a specific timeframe around May 2025. If you're looking for more current events, you'll need to specify a different date range.
Final Answer: In May 2025, India and Pakistan agreed to a ceasefire after escalating tensions, including India's "Operation Sindoor." However, violations were quickly reported, and underlying issues remain a concern. The ceasefire was mediated by the US, with other countries like China urging calm.

> Finished chain.
''' 
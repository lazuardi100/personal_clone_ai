import os
from dotenv import load_dotenv

from agno.agent import Agent
from agno.models.openrouter import OpenRouter
from agno.storage.sqlite import SqliteStorage

load_dotenv()

open_router_api_key = os.getenv("OPENROUTER_API_KEY")

storage = SqliteStorage(
  table_name="chat_data",
  db_file="data.db"
)

agent = Agent(
  model=OpenRouter(
    id="qwen/qwen3-30b-a3b:free",
    api_key=open_router_api_key
  ),
  storage=storage,
  add_history_to_messages=True
)

print("===Type \"exit\" if you wanna close the program===")
while True:
  question = input("Human: ")
  if question == "exit":
    break
  
  answer = agent.run(question)
  print("AI: "+answer.content)


import os
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from agents import (
    get_llm,
    search_technical_guide,
    search_faqs,
    search_historical_tickets,
)

load_dotenv()

tools_map = {
    "search_technical_guide": search_technical_guide,
    "search_faqs": search_faqs,
    "search_historical_tickets": search_historical_tickets,
}

tools = list(tools_map.values())
llm = get_llm().bind_tools(tools)

# Minimal prompt to save input tokens on every turn
SYSTEM_PROMPT = (
    "You are a concise Telecom Support Assistant. "
    "Use tools to look up factual answers. "
    "Respond in 2-3 sentences based strictly on retrieved facts."
)

def chat():
    print("\n==============================================")
    print(" Telecom Multi-Agent RAG Online (Groq) ")
    print(" Type 'exit' or 'quit' to stop.")
    print("==============================================\n")

    while True:
        try:
            user_input = input("User: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ["exit", "quit"]:
                print("Exiting...")
                break

            # Fresh context per turn to prevent token compounding
            messages = [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=user_input)
            ]

            ai_response = llm.invoke(messages)
            messages.append(ai_response)

            if hasattr(ai_response, "tool_calls") and ai_response.tool_calls:
                for tool_call in ai_response.tool_calls:
                    tool_fn = tools_map.get(tool_call["name"])
                    if tool_fn:
                        tool_output = tool_fn.invoke(tool_call["args"])
                        messages.append(ToolMessage(
                            tool_call_id=tool_call["id"],
                            content=str(tool_output)
                        ))

                final_response = llm.invoke(messages)
                print(f"\nAssistant:\n{final_response.content}\n")
            else:
                print(f"\nAssistant:\n{ai_response.content}\n")

        except Exception as e:
            print(f"\nError: {e}\n")

if __name__ == "__main__":
    chat()
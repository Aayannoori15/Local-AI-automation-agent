import asyncio
from agents import Agent, Runner, function_tool, WebSearchTool



@function_tool
def get_weather(city: str) -> str:
    """Get weather information for a city."""
    return f"The weather in {city} is sunny."


math_agent = Agent(
    name="Math Agent",
    instructions="You are a mathematics expert. Solve mathematical problems."
)


assistant = Agent(
    name="Assistant",
    instructions="""
    You are a helpful assistant.
    Use web search for current information.
    Use get_weather for weather queries.
    Delegate mathematical problems to Math Agent.
    """,
    tools=[
        WebSearchTool(),
        get_weather,
        math_agent.as_tool(
            tool_name="math_expert",
            tool_description="Delegate mathematical problems to this agent."
        )
    ]
)

async def main():
    result = await Runner.run(
        assistant,
        "Find information about Python RQ and calculate 25 * 48."
    )

    print(result.final_output)


if __name__ == "__main__":
    asyncio.run(main())
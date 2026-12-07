import os
import ollama
import subprocess
from pathlib import Path



def run_command(cmd: str):
    result = subprocess.run(
        cmd,
        shell=True,
        capture_output=True,
        text=True,
        timeout=15
    )

    return result.stdout + result.stderr


tools = [run_command]

available_functions = {
    "run_command": run_command
}


current_dir = os.getcwd()


messages = [
    {
        "role": "system",
        "content": f"""
        You are a local AI terminal assistant.

        Current working directory: {current_dir}

        Help the user execute terminal tasks.

        Rules:
        - Never delete files.
        - Never modify system-critical files.
        - Use the run_command tool when terminal execution is needed.
        - Do not invent command outputs.
        """
    }
]




while True:

    user_input = input("\nYou: ")

    if user_input.lower() == "exit":
        break

    messages.append({
        "role": "user",
        "content": user_input
    })

    response = ollama.chat(
        model="gemma4:e2b",
        messages=messages,
        tools=tools
    )

    messages.append(response.message)

   

    while response.message.tool_calls:

        for tool_call in response.message.tool_calls:
            function_name = tool_call.function.name
            arguments = tool_call.function.arguments
            if function_name in available_functions:
                output = available_functions[function_name](**arguments)
                messages.append({
                    "role": "tool",
                    "name": function_name,
                    "content": str(output)
                })




        response = ollama.chat(
            model="gemma4:e2b",
            messages=messages,
            tools=tools
        )

        messages.append(response.message)

    print("\nAI:", response.message.content)
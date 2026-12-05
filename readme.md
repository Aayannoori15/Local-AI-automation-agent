
A local AI-powered terminal assistant built using Python and Ollama.

uses a local LLM to understand user instructions, call Python functions, and execute terminal commands.

Features

* Uses locally hosted LLMs through Ollama.
* Supports tool calling.
* Executes terminal commands through Python.
* Maintains conversation history.
* Uses command output to generate responses.

Requirements

* Python 3.10+
* Ollama
* A compatible local LLM.

Installation

Clone the repository:

git clone <repository-url>
cd shellmind

Install dependencies:

pip install ollama

Download a model:

ollama pull gemma4:e2b

Run

python main.py

How it works

1. User provides an instruction.
2. The LLM decides whether a tool is required.
3. Ollama returns a tool call.
4. Python executes the requested function.
5. The execution result is sent back to the LLM.
6. The LLM generates the final response.

Tech Stack

* Python
* Ollama
* Gemma 4
* Subprocess

Note

This project is under development. Terminal command execution should be restricted and validated before use.

License

MIT
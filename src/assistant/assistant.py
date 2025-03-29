from openai import OpenAI
from typing_extensions import override
from openai import AssistantEventHandler
import requests


class Assistant:
    def __init__(
        self,
        instructions: str,
        name: str,
        tools: list,
        tool_map: dict,
        response_format = None,        
        model: str = "gpt-4o-mini",
        client = OpenAI(),
    ) -> None:
        self.client = client
        self.agent = client.beta.assistants.create(
                        instructions=instructions,
                        name=name,
                        tools=tools,
                        model=model,
                        response_format=response_format)
        self.thread = client.beta.threads.create()
        self.tool_map = tool_map

    def addUserMsg(self,instructions:str) -> None:
        self.message = self.client.beta.threads.messages.create(
                    thread_id=self.thread.id,
                    role="user",
                    content=instructions) 
        
    def createRun(self) -> None:
        self.run = self.client.beta.threads.runs.create_and_poll(
                thread_id=self.thread.id,
                assistant_id=self.agent.id,
            )

    def getRunStatus(self) -> str:
        return self.run.status
    
    def getToolOutputs(self) -> list:
        # Define the list to store tool outputs
        tool_outputs = []
        
        # Loop through each tool in the required action section
        for tool in self.run.required_action.submit_tool_outputs.tool_calls:
            print(tool.function.name)
            print(tool.function.arguments)
            try:
                output = self.tool_map[tool.function.name](tool.function.arguments)
            except Exception as e:
                return "Exception occured"+str(e)
            tool_outputs.append({
                "tool_call_id": tool.id,
                "output": output
            })
        return tool_outputs

    def submitToolOutputs(self,tool_outputs:list):
    # Submit all tool outputs at once after collecting them in a list
        if tool_outputs and self.run.required_action.type == "submit_tool_outputs":
            try:
                self.run = self.client.beta.threads.runs.submit_tool_outputs_and_poll(
                thread_id=self.thread.id,
                run_id=self.run.id,
                tool_outputs=tool_outputs
                )
                return "Tools submitted successfully."
            except Exception as e:
                return "Failed to submit tool outputs:"+ str(e)
        else:
            return "No tool outputs to submit."

    def getMessages(self) -> list:
        thread_messages = self.client.beta.threads.messages.list(self.thread.id)
        return thread_messages.data

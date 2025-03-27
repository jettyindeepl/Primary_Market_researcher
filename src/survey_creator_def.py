import requests
import os
from openai import OpenAI

Perplexica_Search = 1
Openai_Search = 2

Search_Function = Openai_Search

tools=[{"type": "function",
            "function": {
               "name": "web_search",
               "description": "Search information related to the query/URL in the internet",
               "parameters":{
                  "type": "object",
                  "properties": {
                    "query": {
                       "type": "string",
                       "description": "The serach query/URL to be looked up in the internet"
                    }
                  },
                  "required":["query"]
               }
              }
            }
          ]



def webSearch(query:str):
    if Search_Function == Perplexica_Search:
      # The API endpoint
      base_url = os.getenv("PERPLEXICA_API_URL", "http://localhost:3001")
      url = f"{base_url}/api/search"

      data = {
      "chatModel": {
          "provider": "openai",
          "model": "gpt-4o-mini"
      },
      "embeddingModel": {
          "provider": "openai",
          "model": "text-embedding-3-large"
      },
      "optimizationMode": "speed",
      "focusMode": "webSearch",
      "query": query,
      "history": []
      }

      # A POST request to the API
      response = requests.post(url, json=data)
      response = response.json()
      return response['message']      
    elif Search_Function == Openai_Search:
      client = OpenAI()
      search_output = client.responses.create(
        model="gpt-4o",
        tools=[{ "type": "web_search_preview" }],
        input=query,
      )
      response = search_output.output_text
      print(response)
      return response


tool_map = {"web_search" : webSearch}

Structured_Output = False

if __name__ == '__main__':
  webSearch("What is the price of nvidia stock today?")
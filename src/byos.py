import openai
import json
import os
import re
from llama_index.core.query_engine import RetrieverQueryEngine
import vectorize_attachment.vectorize_attachment
from vectorize_attachment.vectorize_attachment import MemVectorStore, generate_file_embeddings, VectorStoreRetriever
from llama_index.embeddings.openai import OpenAIEmbedding
import requests
from assistant.assistant import Assistant
from survey_creator_def import tools, tool_map
import json
import ast
from flask import Flask, request, jsonify

app = Flask(__name__)

url = "http://localhost:5000/qa"



#load the format conversion json file
def load_format_conversion():
    format_conversion_path = os.path.join('..', 'prompts','format_conversion.json')    
    try:
        with open(format_conversion_path, 'r') as file:
            format_conversion_prompts = json.load(file)
        return format_conversion_prompts
    except Exception as e:
        # handle errors like finish_reason, refusal, content_filter, etc.
        return "unable to load question generation prompts {e}"

#load schema for the final output in json format
def load_output_schema(file:str = 'output_schema.json') -> dict:
    output_schema_path = os.path.join('..', 'schema',file)    
    # Open the JSON file and load its contents
    with open(output_schema_path, 'r') as file:
        schema = file.read()
        return ast.literal_eval(schema)
        #return(json.load(file))

#load the question_generation json file
def load_question_generation():
    question_generation = os.path.join('..', 'prompts','question_generation.json')    
    try:
        with open(question_generation, 'r') as file:
            question_generation_prompts = json.load(file)
        return question_generation_prompts
    except Exception as e:
        # handle errors like finish_reason, refusal, content_filter, etc.
        return "unable to load question generation prompts {e}"

#load the survey_generation json file
def load_survey_generation():
    survey_generation = os.path.join('..', 'prompts','survey_generation.json')    
    try:
        with open(survey_generation, 'r') as file:
            survey_generation_prompts = json.load(file)
        return survey_generation_prompts
    except Exception as e:
        # handle errors like finish_reason, refusal, content_filter, etc.
        return "unable to load question generation prompts {e}"

#Get response from LLM for a given system instruction & user instruction
def get_response(system_instruction, user_instruction,response_format:dict = None):
    try:
        if response_format == None:
            # create a chat completion using the openAI API
            response = openai.chat.completions.create(
                model = "gpt-4o-mini",
                messages=[
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": user_instruction}
                ])
        else:
            # create a chat completion using the openAI API and a response format
            response = openai.chat.completions.create(
                model = "gpt-4o-mini",
                messages=[
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": user_instruction}
                ],
                response_format = response_format)
        return response.choices[0].message.content
    except Exception as e:
        # handle errors like finish_reason, refusal, content_filter, etc.
        return e    

#Get response from LLM for a given system instruction & user instruction
def get_response_with_tools(system_instructions,user_instructions):

    surveyCreator = Assistant(system_instructions,"survey Creator",tools, tool_map)
    surveyCreator.addUserMsg(user_instructions)
    surveyCreator.createRun()
    print(surveyCreator.getRunStatus())
    while(True):
        if surveyCreator.getRunStatus() == "requires_action":
            tool_outputs = []
            tool_outputs = surveyCreator.getToolOutputs()
            if tool_outputs:
                print(surveyCreator.submitToolOutputs(tool_outputs))
        if surveyCreator.getRunStatus() == "completed":
            break
        else: #needs to be further improved
            break
    #print(surveyCreator.getMessages())
    return surveyCreator.getMessages()[0]


def GenQuestion(p,Qit):
    """p: Survey generation task description
       Qit: is the set of question-answer from the previous iteration"""
    question_generation_prompts = load_question_generation()
    system_instructions = question_generation_prompts["system_instructions"]
    user_instructions = question_generation_prompts["user_instructions"]

    #update task description, which is purpose
    user_instructions = user_instructions.replace('<survey_task_description>',p)

    #update q&a in user instructions
    user_instructions = user_instructions.replace('<question_answer_dict>',str(Qit))

    return(get_response(system_instructions, user_instructions))

def GenSurvey(p,Qit):
    """p: Survey generation task description
       Qit: is the set of question-answer from the previous iteration"""
    survey_generation_prompts = load_survey_generation()
    system_instructions = survey_generation_prompts["system_instructions"]
    user_instructions = survey_generation_prompts["user_instructions"]

    #update task description, which is purpose
    user_instructions = user_instructions.replace('<survey_task_description>',p)

    #update q&a in user instructions
    user_instructions = user_instructions.replace('<question_answer_dict>',str(Qit))

    response = get_response_with_tools(system_instructions,user_instructions)
    #print(response)
    return(str(response))

def GetResponse(q,r):
    """q: question
       r: retriever"""
    answer = "Empyt Response"
    if r is not None:
        query_engine = RetrieverQueryEngine.from_args(r)    
        answer = str(query_engine.query(q))
    #the answer could not be inferred from the attachment, so ask the user to provide an answer
    if answer == "Empyt Response":
        #send a question in post to the client to get an answer
        data = {"question":q}
        # Get user input
        #print(q)
        #answer = input("answer: ")
        answer = requests.post(url,json = data)
    return answer.json()["answer"]
    #return answer

def ConvertTxttoJson(survey_form_txt_fmt:str):
    #load schema from the file to a dict
    format_conversion_prompts = load_format_conversion()
    system_instructions = format_conversion_prompts["system_instructions"]
    user_instructions = format_conversion_prompts["user_instructions"]
    
    #update task description, which is purpose
    user_instructions = user_instructions.replace('<survey_form_in_text_format>',survey_form_txt_fmt)    

    response_format = load_output_schema()
    survey_form = get_response(system_instructions, user_instructions,response_format)
    return survey_form

def byos(p,fp,embed_model = OpenAIEmbedding()):
    """p: Survey generation task description
      fp: Path to attachment"""

    vector_store = MemVectorStore()
    if fp != None:
        #generate embedding of the attachement and store it into an in-memory vector store
        nodes = generate_file_embeddings(fp,embed_model)
        vector_store.add(nodes)
        retriever = VectorStoreRetriever(vector_store, embed_model, query_mode="default", similarity_top_k=2)
    else:
        retriever = None
    

    #initial an empty set of question & answers
    qa_set = {}
    for i in range(1,4): #change to hyper parameter M
        #generate a question and add it to the qa set
        try:
            response = GenQuestion(p,qa_set)

            #from response extract only the question
            match = re.search(r'Question:(.*)Explanation:', response, re.DOTALL)
            question = match.group(1)

            #ask the user to answer the question
            answer = GetResponse(question,retriever)
            #print(answer)
            #add question-answer set into qa set
            qa_set[question] = answer
        except Exception as e:
            print("Exception while calling the llm api", e)
            return        
    #let us generate a survey form now
    survey_form_txt_fmt = GenSurvey(p,qa_set)

    #convert txt fmt to json format
    output =  ConvertTxttoJson(survey_form_txt_fmt)
    return output

@app.route("/", methods=["POST"])
def main():
    # Try to get the parameters from the JSON body
    try:
        data = request.get_json()  # Parse the incoming JSON

        thread_id = data.get('thread_id')
        task_description = data.get('task_description')
        file_path = data.get('file_path')

        if not task_description:
            return jsonify({"error": "Missing task description"}), 400
        else:
            survey = byos(task_description,file_path)
            return(survey)

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)
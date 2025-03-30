import os
import json
import openai
from llama_index.embeddings.openai import OpenAIEmbedding
from vectorize_attachment.vectorize_attachment import MemVectorStore, generate_file_embeddings, VectorStoreRetriever, generate_task_description_embeddings
from llama_index.core.query_engine import RetrieverQueryEngine
import requests
from assistant.assistant import Assistant
from survey_creator_def import tools, tool_map
from byos.survey_format_deep_schema import SurveyFormatDeepSchema
from survey_creator_def import webSearch
import instructor
import ast
import re
import time



class Byos():

    def __init__(
        self,
        task_description: str,
        file_path: str,
        unique_id:str,        
        embed_model = OpenAIEmbedding(),
        inference_model = "gpt-4o-mini"
    ) -> None:
        self.task_description = task_description
        self.qa_set: dict = {}
        self.inference_model = inference_model
        self.object_id = unique_id
        self.vector_store = None
        self.web_search_ouput = {}
        if file_path != None:
            #generate embedding of the attachement and store it into an in-memory vector store
            nodes = generate_file_embeddings(file_path,embed_model)
            #if vector store is not present, create a new one
            if self.vector_store is None:
                self.vector_store = MemVectorStore()
            self.vector_store.add(nodes)
        else:
            self.retriever = None
        #if task_description != None:
            #generate embedding of the task description and store it into an in-memory vector store
        #    node = generate_task_description_embeddings(task_description,embed_model=embed_model)
        #    nodes = [node]
            #if vector store is not present, create a new one
        #    if self.vector_store is None:
        #        self.vector_store = MemVectorStore()
        #        self.vector_store.add(nodes)
        #    else:
        #        self.vector_store.add(nodes)
        if self.vector_store is not None:
            self.retriever = VectorStoreRetriever(self.vector_store, embed_model, query_mode="default", similarity_top_k=2)            
    #update qa set
    def add_to_qa_set(self,item:dict):
        self.qa_set.update(item)

    #get count of qa
    def get_count_qa_set(self):
        return len(self.qa_set)

    #load the question_generation json file
    def _load_question_generation(self):    
        question_generation = os.path.join('prompts','question_generation.json')
        try:
            with open(question_generation, 'r') as file:
                question_generation_prompts = json.load(file)
            return question_generation_prompts
        except Exception as e:
            # handle errors like finish_reason, refusal, content_filter, etc.
            return "unable to load question generation prompts {e}"
        
    def _get_response(self,system_instruction, user_instruction,response_format = None):
        try:
            if response_format == None:
                # create a chat completion using the openAI API
                response = openai.chat.completions.create(
                    model = self.inference_model,
                    messages=[
                        {"role": "system", "content": system_instruction},
                        {"role": "user", "content": user_instruction}
                    ])
            else:
                # create a chat completion using the openAI API and a response format
                    response = openai.chat.completions.create(
                        model = self.inference_model,
                        messages=[
                            {"role": "system", "content": system_instruction},
                            {"role": "user", "content": user_instruction}
                        ],
                        response_format = response_format)
            return response.choices[0].message.content
        except Exception as e:
            # handle errors like finish_reason, refusal, content_filter, etc.
            print(e)
            return e 

    def genQuestion(self):
        question_generation_prompts = self._load_question_generation()
        system_instructions = question_generation_prompts["system_instructions"]
        user_instructions = question_generation_prompts["user_instructions"]

        #update task description, which is purpose
        user_instructions = user_instructions.replace('<survey_task_description>',self.task_description)

        #update q&a in user instructions
        user_instructions = user_instructions.replace('<question_answer_dict>',str(self.qa_set))

        response = self._get_response(system_instructions, user_instructions)

        #from response extract only the question
        match = re.search(r'Question:(.*)Explanation:', response, re.DOTALL)
        question = match.group(1)        
        return question
    
    def getAnswer(self,question):
        answer = "Empty Response"
        if self.retriever is not None:
            query_engine = RetrieverQueryEngine.from_args(self.retriever)    
            answer = str(query_engine.query(question))
            data = {"answer_found": True,
                     "response":answer}
        #the answer could not be inferred from the attachment, so ask the user to provide an answer
        if answer == "Empty Response":
            #send a question in post to the client to get an answer
            data = {"answer_found": False,
                "response":question}
        return data
    
    #load the survey_generation json file
    def _load_survey_generation(self):
        survey_generation = os.path.join( 'prompts','survey_generation.json')    
        try:
            with open(survey_generation, 'r') as file:
                survey_generation_prompts = json.load(file)
            return survey_generation_prompts
        except Exception as e:
            # handle errors like finish_reason, refusal, content_filter, etc.
            return "unable to load question generation prompts {e}"
        
    #load the web_search_query json file
    def _load_web_search_query(self):
        web_search_query = os.path.join( 'prompts','web_search_prompt_generation.json')    
        try:
            with open(web_search_query, 'r') as file:
                web_search_query_prompts = json.load(file)
            return web_search_query_prompts
        except Exception as e:
            # handle errors like finish_reason, refusal, content_filter, etc.
            return "unable to load question generation prompts {e}"

    def genSurvey(self):
        survey_generation_prompts = self._load_survey_generation()
        system_instructions = survey_generation_prompts["system_instructions"]
        user_instructions = survey_generation_prompts["user_instructions"]

        #update task description, which is purpose
        user_instructions = user_instructions.replace('<survey_task_description>',self.task_description)

        #update q&a in user instructions
        user_instructions = user_instructions.replace('<question_answer_dict>',str(self.qa_set))

        #update web search results
        user_instructions = user_instructions.replace('<web_search_results>',str(self.web_search_ouput))

        #read schema for the final output in json format
        response_format = self._load_output_schema("deep_output_schema.json")

        response = self._get_response(system_instructions,user_instructions,response_format)
        #print(response)
        valid_survey = self._validate_survey(response)
        return (valid_survey)
        #return(self._ConvertTxttoJson(str(response)))

    def genWebSearch(self):
        web_search_query_prompts = self._load_web_search_query()
        system_instructions = web_search_query_prompts["system_instructions"]
        user_instructions = web_search_query_prompts["user_instructions"]

        #update task description, which is purpose
        user_instructions = user_instructions.replace('<survey_task_description>',self.task_description)

        #update q&a in user instructions
        user_instructions = user_instructions.replace('<question_answer_dict>',str(self.qa_set))

        #load web search query schema
        response_format = self._load_output_schema("web_search_prompt_schema.json")
        web_queries = self._get_response(system_instructions, user_instructions, response_format)
        web_queries = json.loads(web_queries)
        print(web_queries)

        if web_queries.get("web_search_query1"):
            web_search_result1 = webSearch(web_queries.get("web_search_query1"))
        if web_queries.get("web_search_query2"):
            web_search_result2 = webSearch(web_queries.get("web_search_query2"))

        #build a dict
        self.web_search_ouput = {web_queries.get("web_search_query1"):web_search_result1,
                            web_queries.get("web_search_query2"):web_search_result2}
    
    #Get response from LLM for a given system instruction & user instruction
    def _get_response_with_tools(self,system_instructions,user_instructions, response_format = None):

        surveyCreator = Assistant(system_instructions,"survey Creator",tools, tool_map, response_format)
        surveyCreator.addUserMsg(user_instructions)
        surveyCreator.createRun()
        print(surveyCreator.getRunStatus())
        while(True):
            if surveyCreator.getRunStatus() == "completed":
                break            
            elif surveyCreator.getRunStatus() == "requires_action":
                tool_outputs = []
                tool_outputs = surveyCreator.getToolOutputs()
                if tool_outputs:
                    print(tool_outputs)
                    print(surveyCreator.submitToolOutputs(tool_outputs))
            else: #needs to be further improved
                #wait for 1 second
                time.sleep(1)
                print(surveyCreator.getRunStatus())
        print(surveyCreator.getMessages())
        return surveyCreator.getMessages()[0]
    
    def _ConvertTxttoJson(self,survey_form_txt_fmt:str):
        #load schema from the file to a dict
        format_conversion_prompts = self._load_format_conversion()
        system_instructions = format_conversion_prompts["system_instructions"]
        user_instructions = format_conversion_prompts["user_instructions"]
        
        #update task description, which is purpose
        user_instructions = user_instructions.replace('<survey_form_in_text_format>',survey_form_txt_fmt)    


        response_format = self._load_output_schema()
        survey_form = self._get_response(system_instructions, user_instructions,response_format)
        return survey_form
    
    #load the format conversion json file
    def _load_format_conversion(self):
        format_conversion_path = os.path.join( 'prompts','format_conversion.json')    
        try:
            with open(format_conversion_path, 'r') as file:
                format_conversion_prompts = json.load(file)
            return format_conversion_prompts
        except Exception as e:
            # handle errors like finish_reason, refusal, content_filter, etc.
            return "unable to load question generation prompts {e}"
        
    def _load_output_schema(self,file:str = 'output_schema.json') -> dict:
        output_schema_path = os.path.join( 'schema',file)  
        #print(f"output_schema_path: {output_schema_path}")  
        # Open the JSON file and load its contents
        with open(output_schema_path, 'r') as file:
            #schema = file.read()
            #print(f"schema: {schema}")
            #return ast.literal_eval(schema)
            schema = json.load(file)
            #print(f"schema: {schema}")
            return schema


    #load the survey_correction json file
    def _load_survey_correction(self, file:str = 'survey_correction.json'):            
        survey_correction = os.path.join( 'prompts',file)    
        try:
            with open(survey_correction, 'r') as file:
                survey_correction_prompts = json.load(file)
            return survey_correction_prompts
        except Exception as e:
            # handle errors like finish_reason, refusal, content_filter, etc.
            return "unable to load question generation prompts {e}"

    def _validate_survey(self,survey_json:str):
        #validate the survey
        #Survey.model_validate_json(survey_json)

        try:
            SurveyFormatDeepSchema.model_validate_json(survey_json)
            return(survey_json)
        except Exception as e:
            Errors = (f"Errors found during json validation: {e}")
            print(Errors)
            #load the survey_correction json file
            survey_correction_prompts = self._load_survey_correction()
            system_instructions = survey_correction_prompts["system_instructions"]
            user_instructions = survey_correction_prompts["user_instructions"]
            #update task description, which is purpose
            user_instructions = user_instructions.replace('<survey_form_in_json_format>',survey_json)
            user_instructions = user_instructions.replace('<Errors>',Errors)

            #load survey generation schema
            response_format = self._load_output_schema("deep_output_schema.json")
            #call the _get_response function to get the corrected survey
            response = self._get_response(system_instructions, user_instructions, response_format=response_format)
            return(response)
        
    def convert_qtype(self, survey_json):
        #convert the question type
        qtype_to_blockid = {"Rating_Scale_Question": "GQ",
                            "Yes_or_No_Question": "D3",
                            "Open_Ended_Question": "GD",
                            "Matrix_Question": "P2",
                            "Checkbox_Question": "IB",
                            "Single_Select_Question": "H5",
                            "Net_Promoter_Score_Question": "HG",
                            "Slider_Question": "C0"}
        try:
            for section in survey_json["sections"]:
                for question_item in section["questions"]:
                    q = question_item["question"]
                    del question_item["question"]
                    block_id = qtype_to_blockid[q["qtype"]]
                    q["qtype"] = block_id
                    #take content of question_item and place it directly in the question
                    question_item.update(q)
        except Exception as e:
            print(f"Error in converting question type: {e}")
        #convert the dict back to json
        return survey_json

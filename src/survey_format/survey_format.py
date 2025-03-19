from typing import List
from pydantic import BaseModel, Field, field_validator, model_validator, ValidationInfo
from typing_extensions import Annotated, List, Optional
from enum import Enum
import openai
import instructor
from llama_index.embeddings.openai import OpenAIEmbedding
import numpy as np



QuestionTypes = Enum('QuestionTypes', [('Single_Select_Questions', 1), ('Rating_Scale_Questions', 2), ('Yes_or_No_Questions', 3), ('Open_Ended_Questions', 4), ('Matrix_Questions', 5), ('Checkbox_Questions', 6),('Net_Promoter_Score_Questions', 7), ('Slider_Questions', 8)])

def get_embedding(text: str) -> List[float]:
    # Call the embedding function to get the embedding of the text
    embedding = OpenAIEmbedding().get_text_embedding(text)
    return embedding

def get_embeddings_QuestionTypes() -> List[List[float]]:
    # Get the embeddings of the QuestionTypes
    question_types = list(QuestionTypes)
    embeddings = []
    for question_type in question_types:
        embeddings.append(get_embedding(question_type.name))
    return embeddings

def similarity(embedding1: List[float], embedding2: float) -> float:
    # Calculate the similarity between two embeddings
    """Get top nodes by similarity to the query."""
    # dimensions: D
    qembed_np = np.array(embedding2)
    # dimensions: N x D
    dembed_np = np.array(embedding1)
    # dimensions: N
    dproduct_arr = np.dot(dembed_np, qembed_np)
    # dimensions: N
    norm_arr = np.linalg.norm(qembed_np) * np.linalg.norm(
        dembed_np, axis=1, keepdims=False
    )
    # dimensions: N
    cos_sim_arr = dproduct_arr / norm_arr

    # find the index of the maximum similarity
    max_index = np.argmax(cos_sim_arr)
    
    return max_index

class ScaleType(BaseModel):
    minimum: int
    maximum: int
    minimum_label: str
    maximum_label: str

class Question(BaseModel):
    question_id: int
    question_type: QuestionTypes 
    question_description: str
    options: List[str]
    statements: List[str]
    scale: Optional[ScaleType] = None
    allow_other: bool

    @field_validator('question_type',mode='after')
    def check_question_type(cls, question_type, info: ValidationInfo):
        print("Checking question type")
        if question_type is None:
            raise ValueError(f"In question id: {info.data['question_id']} question_type should be defined.")
        else:
            if question_type not in QuestionTypes:
                print(f"Question type {question_type} not in QuestionTypes, calculating similarity...")
                #get the embedding of the question type
                embedding = get_embedding(question_type)
                #load the embeddings of the question types
                embeddings = np.load('question_types_embeddings.npy')
                #calculate similarity between the question type and the question
                max_index = similarity(embeddings, embedding)
                question_type = QuestionTypes(max_index+1)         
                print(f"Assigned question_type: {question_type}")

        return question_type

    @field_validator('scale',mode='after',check_fields=['question_type'])
    def check_scale(cls, scale, info: ValidationInfo):
        print("Checking scale")
        if info.data['question_type'] == QuestionTypes.Rating_Scale_Questions:
            if scale is None:
                raise ValueError(f"In question id: {info.data['question_id']} Rating Scale Questions must have a scale defined and a scale should be defined with minimum - minimum value in the scale, maximum - maximum value in the sccale , minimum_label - a lable for minimum value and maximum_label - a lable for maximum value.")
            if scale is not ScaleType:
                raise ValueError(f"In question id: {info.data['question_id']} scale should be defined with minimum - minimum value in the scale, maximum - maximum value in the sccale , minimum_label - a lable for minimum value and maximum_label - a lable for maximum value.")
            else:
                if scale.minimum is None:
                    raise ValueError(f"In question id: {info.data['question_id']} Rating Scale Questions must have a minimum defined.")
                if scale.maximum is None:
                    raise ValueError(f"In question id: {info.data['question_id']} Rating Scale Questions must have a maximum defined.")
                if scale.minimum_label is None:
                    raise ValueError(f"In question id: {info.data['question_id']} Rating Scale Questions must have a minimum_label defined.")
                if scale.maximum_label is None:
                    raise ValueError(f"In question id: {info.data['question_id']} Rating Scale Questions must have a maximum_label defined.")
                
        if info.data['question_type'] == QuestionTypes.Net_Promoter_Score_Questions:
            if scale is None:
                raise ValueError(f"In question id: {info.data['question_id']} Net promoter score Questions must have a scale defined and a scale should be defined with minimum - minimum value in the scale, maximum - maximum value in the sccale , minimum_label - a lable for minimum value and maximum_label - a lable for maximum value.")
            if scale is not ScaleType:
                raise ValueError(f"In question id: {info.data['question_id']} scale should be defined with minimum - minimum value in the scale, maximum - maximum value in the sccale , minimum_label - a lable for minimum value and maximum_label - a lable for maximum value.")
            else:
                if scale.minimum is None:
                    raise ValueError(f"In question id: {info.data['question_id']} Net promoter score Questions must have a minimum defined.")
                if scale.maximum is None:
                    raise ValueError(f"In question id: {info.data['question_id']} Net promoter score Questions must have a maximum defined.")
                if scale.minimum_label is None:
                    raise ValueError(f"In question id: {info.data['question_id']} Net promoter score Questions must have a minimum_label defined.")
                if scale.maximum_label is None:
                    raise ValueError(f"In question id: {info.data['question_id']} Net promoter score Questions must have a maximum_label defined.")
        return scale 
    
    @field_validator('options',mode='after', check_fields=['question_type'])
    def check_options(cls, options, info: ValidationInfo):
        if info.data['question_type'] is None:
            raise ValueError(f"In question id: {info.data['question_id']} Every question must contain a valid question_type.")
        print("Checking options and validationinfo: ", info.data)
        print("Checking options and question type: ", info.data['question_type'])  
        if info.data['question_type'] == QuestionTypes.Single_Select_Questions:
            if len(options) < 2:
                raise ValueError(f"In question id: {info.data['question_id']} Single_Select_Questions must have atleast 2 options defined.")
        if info.data['question_type'] == QuestionTypes.Matrix_Questions:
            if len(options) < 2:
                raise ValueError(f"In question id: {info.data['question_id']} Matrix_Questions must have atleast 2 statements defined.")
        if info.data['question_type'] == QuestionTypes.Checkbox_Questions:
            if len(options) < 2:
                raise ValueError(f"In question id: {info.data['question_id']} Checkbox_Questions must have atleast 2 options defined.")
        if info.data['question_type'] == QuestionTypes.Dropdown_Questions:
            if len(options) < 2:
                raise ValueError(f"In question id: {info.data['question_id']} Dropdown_Questions must have atleast 2 options defined.")
        if info.data['question_type'] == QuestionTypes.Yes_or_No_Questions:
            if len(options) != 2:
                raise ValueError(f"In question id: {info.data['question_id']} Yes or No questions must have only 2 options defined.")
        if info.data['question_type'] == QuestionTypes.Net_Promoter_Score_Questions:
            if len(options) != 0:
                raise ValueError(f"In question id: {info.data['question_id']} Net promoter score questions should not have any options defined.")
        if info.data['question_type'] == QuestionTypes.Slider_Questions:
            if len(options) != 0:
                raise ValueError(f"In question id: {info.data['question_id']} Slider_Questions should not have any options defined.")
        if info.data['question_type'] == QuestionTypes.Open_Ended_Questions:
            if len(options) != 0:
                raise ValueError(f"In question id: {info.data['question_id']} Open_Ended_Questions should not have any options defined.")
        if info.data['question_type'] == QuestionTypes.Rating_Scale_Questions:
            if len(options) != 0:
                raise ValueError(f"In question id: {info.data['question_id']} Rating_Scale_Questions should not have any options defined.")
        return options

    @field_validator('options',mode='after')
    def check_statements(cls, statements, info: ValidationInfo):
        if info.data['question_type'] == QuestionTypes.Matrix_Questions:
            if len(statements) < 2:
                raise ValueError(f"In question id: {info.data['question_id']} Matrix_Questions must have atleast 2 statements defined.")
        if info.data['question_type'] != QuestionTypes.Matrix_Questions:
            if len(statements) != 0:
                raise ValueError(f"In question id: {info.data['question_id']} Only matrix_question types are allowed to have statements.\
                                  If they are not matrix questions then options should be used for listing different answer choices.")
        return statements

    @field_validator('allow_other',mode='after',check_fields=['question_type'])
    def check_allow_other(cls, allow_other, info: ValidationInfo):
        print("Checking allow_other")
        if info.data['question_type'] == QuestionTypes.Checkbox_Questions:
            if allow_other is not True:
                raise ValueError(f"In question id: {info.data['question_id']} Checkbox_Questions should have allow_other as True.")
        if info.data['question_type'] != QuestionTypes.Checkbox_Questions:
            if allow_other is not False:
                allow_other = False
        return allow_other
    
    @field_validator('question_description',mode='after')
    def check_question_description(cls, question_description, info: ValidationInfo):
        print("Checking question description")
        if len(question_description) == 0:
            raise ValueError(f"In question id: {info.data['question_id']} question_description should not be empty.")
        return question_description
    
    @field_validator('question_id',mode='after')
    def check_question_id(cls, question_id, info: ValidationInfo):
        print("Checking question id")
        if question_id < 0:
            raise ValueError(f"In question id: {info.data['question_id']} question_id should be a positive integer.")
        return question_id
    

    
class Section(BaseModel):
    section_title: str
    section_questions: List[Question]

class Survey(BaseModel):

    survey_title: str
    survey_introduction: str
    survey_sections: List[Section]
    survey_conclusion: str

    #@model_validator(mode="after")
    #def validate_constraints(self):
    #    print(self.json())
    #    error = ""
    #    for section in self.survey_sections:
    #        print(section)
    #        for question in section.section_questions:
    #            if question.question_type.value == 1: #single select question
    #                question.question_type = QuestionTypes.Single_Select_Questions
    #                question.allow_other = False
    #                question.scale = None
    #                question.statements = None
    #                if(len(question.options) < 2):
    #                    error = error + (f"In question ID {question.question_id} :Single select question must have more than 2 options.\n")
    #            if question.question_type.value == 2: #rating scale question
    #                question.allow_other = False
    #                question.statements = None
    #                question.options = None
    #                if question.scale is None:
    #                    error = error + (f"In question ID {question.question_id} :Rating scale question must have a scale defined.\n")
    #            if question.question_type.value == 3: #Yes/No question
    #                question.allow_other = False
    #                question.scale = None
    #                question.statements = None
    #                if(len(question.options) > 2):
    #                    #change the type to Multiple choice question
    #                    question.question_type = QuestionTypes.Single_Select_Questions    
    #            if question.question_type.value == 4: #open ended question
    #                question.allow_other = False
    #                question.scale = None
    #                question.statements = None
    #                question.options = None            
    #            if question.question_type.value == 5: #matrix question
    #                question.allow_other = False
    #                question.scale = ScaleType()            
    #                if(len(question.statements) < 2):
    #                    error = error +(f"In question ID {question.question_id} :Matrix questions must contain atleast 2 statements.\n")
    #                if(len(question.options) < 2):
    #                    error = error +(f"In question ID {question.question_id} :Matrix questions must have atleast 2 options.\n")            
    #            if question.question_type.value == 6: #check box question
    #                question.allow_other = True
    #                question.scale = None
    #                question.statements = None        
    #                if(len(question.options) < 2):
    #                    error = error +(f"In question ID {question.question_id} :Checkbox questions must have more than 2 options.\n")
    #            if question.question_type.value == 8: #Net promoter score questions
    #                question.allow_other = False
    #                question.statements = None             
    #                question.scale.minimum = 0
    #                question.scale.maximum = 10
    #                question.options = None
    #                if not len(question.scale.minimum_label):
    #                    error = error +(f"In question ID {question.question_id} :minimum_lable must have a description.\n")
    #                if not len(question.scale.maximum_label):
    #                    error = error +(f"In question ID {question.question_id} :maximum_lable must have a description.\n")
    #            if question.question_type.value == 10: #slider question
    #                question.allow_other = False
    #                question.statements = None             
    #                question.options = None
    #                if question.scale is None:
    #                    error = error +(f"In question ID {question.question_id} :Slider scale question must have a scale defined.\n")          
    #    if error != "":
    #        print(error)
    #        raise ValueError(error)
    #    return(self) 



if __name__ == '__main__':
    # create a chat completion using the openAI API
    client = instructor.from_openai(openai.OpenAI())

    response = client.chat.completions.create(
        model = "gpt-4o-mini",
        messages=[
            {"role": "system", "content": "Create a survey questionaire out from the user description."},
            {"role": "user", "content": "I want to create a survey on children playing habits."}
        ],
        max_retries = 3,
    response_model= Survey)
    
    print(response)  

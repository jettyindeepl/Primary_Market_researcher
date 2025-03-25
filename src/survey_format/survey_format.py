from typing import List
from pydantic import BaseModel, Field, field_validator, model_validator, ValidationInfo, ConfigDict
from typing_extensions import Annotated, List, Optional
from enum import Enum
import openai
import instructor
from llama_index.embeddings.openai import OpenAIEmbedding
import numpy as np
import os



QuestionTypes = ['Single_Select_Questions', 'Rating_Scale_Questions','Yes_or_No_Questions','Open_Ended_Questions','Matrix_Questions','Checkbox_Questions','Net_Promoter_Score_Questions','Slider_Questions']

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

class label(BaseModel):
    min_label: str
    max_label: str

class ScaleType(BaseModel):
    min: int
    max: int
    labels: label

class Question(BaseModel):
    id: int
    qtype: str 
    question: str
    options: Optional[List[str]] = None
    statements: Optional[List[str]] = None
    scale: Optional[ScaleType] = None
    allow_other: bool

    @field_validator('qtype',mode='before',check_fields=False)
    def check_question_type(cls, qtype, info: ValidationInfo):
        print("Checking question type")
        if qtype is None:
            raise ValueError(f"In question id: {info.data['question_id']} question_type should be defined.")
        else:
            if qtype not in QuestionTypes:
                print(f"Question type {qtype} not in QuestionTypes, calculating similarity...")
                #get the embedding of the question type
                embedding = get_embedding(qtype)
                #load the embeddings of the question types
                
                # Get the current directory
                current_dir = os.path.dirname(os.path.abspath(__file__))
                
                # Join the current directory with the file name
                file_path = os.path.join(current_dir, 'question_types_embeddings.npy')
                
                # Load the embeddings
                embeddings = np.load(file_path, allow_pickle=True)
                #calculate similarity between the question type and the question
                max_index = similarity(embeddings, embedding)
                qtype = QuestionTypes[max_index+1]         
                print(f"Assigned question_type: {qtype}")

        return qtype

    @field_validator('scale',mode='after',check_fields=['qtype'])
    def check_scale(cls, scale, info: ValidationInfo):
        print("Checking scale")
        if info.data['qtype'] == 'Rating_Scale_Questions':
            if scale is None:
                raise ValueError(f"In question id: {info.data['id']} Rating Scale Questions must have a scale defined and a scale should be defined with minimum - minimum value in the scale, maximum - maximum value in the sccale , minimum_label - a lable for minimum value and maximum_label - a lable for maximum value.")
            if scale is not ScaleType:
                raise ValueError(f"In question id: {info.data['id']} scale should be defined with minimum - minimum value in the scale, maximum - maximum value in the sccale , minimum_label - a lable for minimum value and maximum_label - a lable for maximum value.")
            else:
                if scale.min is None:
                    raise ValueError(f"In question id: {info.data['id']} Rating Scale Questions must have a minimum defined.")
                if scale.max is None:
                    raise ValueError(f"In question id: {info.data['id']} Rating Scale Questions must have a maximum defined.")
                if scale.labels.min_label is None:
                    raise ValueError(f"In question id: {info.data['id']} Rating Scale Questions must have a minimum_label defined.")
                if scale.labels.max_label is None:
                    raise ValueError(f"In question id: {info.data['id']} Rating Scale Questions must have a maximum_label defined.")
                
        elif info.data['qtype'] == 'Net_Promoter_Score_Questions':
            if scale is None:
                raise ValueError(f"In question id: {info.data['id']} Net promoter score Questions must have a scale defined and a scale should be defined with minimum - minimum value in the scale, maximum - maximum value in the sccale , minimum_label - a lable for minimum value and maximum_label - a lable for maximum value.")
            if scale is not ScaleType:
                raise ValueError(f"In question id: {info.data['id']} scale should be defined with minimum - minimum value in the scale, maximum - maximum value in the sccale , minimum_label - a lable for minimum value and maximum_label - a lable for maximum value.")
            else:
                if scale.min is None:
                    raise ValueError(f"In question id: {info.data['id']} Net promoter score Questions must have a minimum defined.")
                if scale.max is None:
                    raise ValueError(f"In question id: {info.data['id']} Net promoter score Questions must have a maximum defined.")
                if scale.labels.min_label is None:
                    raise ValueError(f"In question id: {info.data['id']} Net promoter score Questions must have a minimum_label defined.")
                if scale.labels.max_label is None:
                    raise ValueError(f"In question id: {info.data['id']} Net promoter score Questions must have a maximum_label defined.")
        else:
            if scale is not None:
                raise ValueError(f"In question id: {info.data['id']} {info.data['qtype']} should not have a scale defined. Instead a scale should be defined only for a Rating_Scale_Questions or a Net_Promoter_Score_Questions.")
        return scale 
    
    @field_validator('options',mode='after', check_fields=['qtype'])
    def check_options(cls, options, info: ValidationInfo):
        print("Checking options")
        if info.data['qtype'] is None:
            raise ValueError(f"In question id: {info.data['id']} Every question must contain a valid question_type.")
        print("Checking options and validationinfo: ", info.data)
        print("Checking options and question type: ", info.data['qtype'])  
        if info.data['qtype'] == 'Single_Select_Questions':
            if len(options) < 2:
                raise ValueError(f"In question id: {info.data['id']} Single_Select_Questions must have atleast 2 options defined.")
        if info.data['qtype'] == 'Matrix_Questions':
            if options is None:
                raise ValueError(f"In question id: {info.data['id']} Matrix_Questions must have statements defined and statements must correspond to individual assertions or claims.\
                                 and also ensure that matrix questions have options defined, options should correspond to waht the user can select against the statments.\
                                     for eg: in likert scale questions, options could be 'Strongly Agree', 'Agree', 'Neutral', 'Disagree', 'Strongly Disagree'. \
                                     In frequency matrix questions, options could be 'Never', 'Rarely', 'Sometimes', 'Often', 'Always'.\
                                     In importance matrix questions, options could be 'Not Important', 'Slightly Important', 'Moderately Important', 'Important', 'Very Important'.\
                                     In satisfaction matrix questions, options could be 'Very Dissatisfied', 'Dissatisfied', 'Neutral', 'Satisfied', 'Very Satisfied' and so on.")
            elif len(options) < 2:
                raise ValueError(f"In question id: {info.data['id']} Matrix_Questions must have statements defined and statements must correspond to individual assertions or claims.\
                                 and also ensure that matrix questions have options defined, options should correspond to waht the user can select against the statments.\
                                     for eg: in likert scale questions, options could be 'Strongly Agree', 'Agree', 'Neutral', 'Disagree', 'Strongly Disagree'. \
                                     In frequency matrix questions, options could be 'Never', 'Rarely', 'Sometimes', 'Often', 'Always'.\
                                     In importance matrix questions, options could be 'Not Important', 'Slightly Important', 'Moderately Important', 'Important', 'Very Important'.\
                                     In satisfaction matrix questions, options could be 'Very Dissatisfied', 'Dissatisfied', 'Neutral', 'Satisfied', 'Very Satisfied' and so on.")
        if info.data['qtype'] == 'Checkbox_Questions':
            if options is None:
                raise ValueError(f"In question id: {info.data['id']} Checkbox_Questions must have options defined.")
            elif len(options) < 2:
                raise ValueError(f"In question id: {info.data['id']} Checkbox_Questions must have atleast 2 options defined.")
        if info.data['qtype'] == 'Yes_or_No_Questions':
            if options is None:
                raise ValueError(f"In question id: {info.data['id']} Yes or No questions must have exactly 2 options defined.")
            elif len(options) != 2:
                raise ValueError(f"In question id: {info.data['id']} Yes or No questions must have only 2 options defined.")
        if info.data['qtype'] == 'Net_Promoter_Score_Questions':
            if options is not None and len(options) != 0:
                raise ValueError(f"In question id: {info.data['id']} Net promoter score questions should not have any options defined.")
        if info.data['qtype'] == 'Slider_Questions':
            if options is not None and len(options) != 0:
                raise ValueError(f"In question id: {info.data['id']} Slider_Questions should not have any options defined.")
        if info.data['qtype'] == 'Open_Ended_Questions':
            if options is not None and len(options) != 0:
                raise ValueError(f"In question id: {info.data['id']} Open_Ended_Questions should not have any options defined.")
        if info.data['qtype'] == 'Rating_Scale_Questions':
            if options is not None and len(options) != 0:
                raise ValueError(f"In question id: {info.data['id']} Rating_Scale_Questions should not have any options defined. Instead a scale should be defined. Or consider reclassifying the qtype.")
        return options

    @field_validator('statements',mode='after')
    def check_statements(cls, statements, info: ValidationInfo):
        print("Checking statements")
        if info.data['qtype'] == 'Matrix_Questions':
            if isinstance(statements, list):
                if len(statements) < 2:
                    raise ValueError(f"In question id: {info.data['id']} Matrix_Questions must have statements defined and statements must correspond to individual assertions or claims.\
                                 and also ensure that matrix questions have options defined, options should correspond to waht the user can select against the statments.\
                                     for eg: in likert scale questions, options could be 'Strongly Agree', 'Agree', 'Neutral', 'Disagree', 'Strongly Disagree'. \
                                     In frequency matrix questions, options could be 'Never', 'Rarely', 'Sometimes', 'Often', 'Always'.\
                                     In importance matrix questions, options could be 'Not Important', 'Slightly Important', 'Moderately Important', 'Important', 'Very Important'.\
                                     In satisfaction matrix questions, options could be 'Very Dissatisfied', 'Dissatisfied', 'Neutral', 'Satisfied', 'Very Satisfied' and so on.")
            else:
                raise ValueError(f"In question id: {info.data['id']} Matrix_Questions must have statements defined and statements must correspond to individual assertions or claims.\
                                 and also ensure that matrix questions have options defined, options should correspond to waht the user can select against the statments.\
                                     for eg: in likert scale questions, options could be 'Strongly Agree', 'Agree', 'Neutral', 'Disagree', 'Strongly Disagree'. \
                                     In frequency matrix questions, options could be 'Never', 'Rarely', 'Sometimes', 'Often', 'Always'.\
                                     In importance matrix questions, options could be 'Not Important', 'Slightly Important', 'Moderately Important', 'Important', 'Very Important'.\
                                     In satisfaction matrix questions, options could be 'Very Dissatisfied', 'Dissatisfied', 'Neutral', 'Satisfied', 'Very Satisfied' and so on.")
        if info.data['qtype'] != 'Matrix_Questions':
            if isinstance(statements, list):
                    raise ValueError(f"In question id: {info.data['id']} Only matrix_question types are allowed to have statements.\
                                  If they are not matrix questions then options should be used for listing different answer choices.")
        return statements

    @field_validator('allow_other',mode='after',check_fields=['qtype'])
    def check_allow_other(cls, allow_other, info: ValidationInfo):
        print("Checking allow_other")
        if info.data['qtype'] == 'Checkbox_Questions':
            allow_other = True
        if info.data['qtype'] != 'Checkbox_Questions':
                allow_other = False
        return allow_other
    
    @field_validator('question',mode='after', check_fields=False)
    def check_question_description(cls, question, info: ValidationInfo):
        print("Checking question description")
        if len(question) == 0:
            raise ValueError(f"In question id: {info.data['id']} question_description should not be empty.")
        return question
    
    @field_validator('id',mode='after',check_fields=False)
    def check_question_id(cls, id, info: ValidationInfo):
        print("Checking question id")
        if id < 0:
            raise ValueError(f"In question id: {info.data['id']} question_id should be a positive integer.")
        return id
    

    
class Section(BaseModel):
    section_title: str
    questions: List[Question]

class Survey(BaseModel):
    model_config = ConfigDict(strict = True)
    title: str
    introduction: str
    sections: List[Section]
    conclusion: str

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

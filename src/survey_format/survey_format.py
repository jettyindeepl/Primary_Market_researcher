from typing import List
from pydantic import BaseModel, Field, field_validator, model_validator
from typing_extensions import Annotated
from enum import Enum
import openai


QuestionTypes = Enum('QuestionTypes', [('Single_Select_Questions', 1), ('Rating_Scale_Questions', 2), ('Yes_or_No_Questions', 3), ('Open_Ended_Questions', 4), ('Matrix_Questions', 5), ('Checkbox_Questions', 6), ('Dropdown_Questions', 7),('Net_Promoter_Score_Questions', 8), ('Picture_Choice_Questions', 9), ('Slider_Questions', 10)])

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
    scale: ScaleType
    allow_other: bool
    rating: List[str] 

class Section(BaseModel):
    section_title: str
    section_questions: List[Question]

class Survey(BaseModel):

    survey_title: str
    survey_introduction: str
    survey_sections: List[Section]
    survey_conclusion: str

    @model_validator(mode="after")
    def validate_constraints(self):
        print(self.json())
        error = ""
        for section in self.survey_sections:
            print(section)
            for question in section.section_questions:
                if question.question_type.value == 1: #single select question
                    question.question_type = QuestionTypes.Single_Select_Questions
                    question.allow_other = False
                    question.scale = ScaleType()
                    question.statements = None
                    if(len(question.options) < 2):
                        error = error + (f"In question ID {question.question_id} :Single select question must have more than 2 options.\n")
                if question.question_type.value == 2: #rating scale question
                    question.allow_other = False
                    question.statements = None
                    question.options = None
                    if question.scale == ScaleType():
                        error = error + (f"In question ID {question.question_id} :Rating scale question must have a scale defined.\n")
                if question.question_type.value == 3: #Yes/No question
                    question.allow_other = False
                    question.scale = ScaleType()
                    question.statements = None
                    if(len(question.options) > 2):
                        #change the type to Multiple choice question
                        question.question_type = QuestionTypes.Single_Select_Questions    
                if question.question_type.value == 4: #open ended question
                    question.allow_other = False
                    question.scale = ScaleType()
                    question.statements = None
                    question.options = None            
                if question.question_type.value == 5: #matrix question
                    question.allow_other = False
                    question.scale = ScaleType()            
                    if(len(question.statements) < 2):
                        error = error +(f"In question ID {question.question_id} :Matrix questions must contain atleast 2 statements.\n")
                    if(len(question.options) < 2):
                        error = error +(f"In question ID {question.question_id} :Matrix questions must have atleast 2 options.\n")            
                if question.question_type.value == 6: #check box question
                    question.allow_other = True
                    question.scale = ScaleType()
                    question.statements = None        
                    if(len(question.options) < 2):
                        error = error +(f"In question ID {question.question_id} :Checkbox questions must have more than 2 options.\n")
                if question.question_type.value == 8: #Net promoter score questions
                    question.allow_other = False
                    question.statements = None             
                    question.scale.minimum = 0
                    question.scale.maximum = 10
                    question.options = None
                    if not len(question.scale.minimum_label):
                        error = error +(f"In question ID {question.question_id} :minimum_lable must have a description.\n")
                    if not len(question.scale.maximum_label):
                        error = error +(f"In question ID {question.question_id} :maximum_lable must have a description.\n")
                if question.question_type.value == 10: #slider question
                    question.allow_other = False
                    question.statements = None             
                    question.options = None
                    if question.scale == ScaleType():
                        error = error +(f"In question ID {question.question_id} :Slider scale question must have a scale defined.\n")          
        if error != "":
            print(error)
            raise ValueError(error)
        return(self) 



if __name__ == '__main__':
    # create a chat completion using the openAI API
    response = openai.beta.chat.completions.parse(
        model = "gpt-4o-mini",
        messages=[
            {"role": "system", "content": "Create a survey questionaire out from the user description. Ensure there are matrix questions. A matrix type question must contain 'statements' as rows and 'options' as columns.Ensure completion.Let's think step by step."},
            {"role": "user", "content": "I want to create a survey on children playing habits."}
        ],
    response_format= Survey)
    
    survey_answ = response.choices[0].message

    #If the model refuses to respond, you will get a refusal message
    if (survey_answ.refusal):
        print(survey_answ.refusal)
    else:
        print(survey_answ.parsed.json())    
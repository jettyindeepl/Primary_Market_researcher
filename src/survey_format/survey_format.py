from typing import List
from pydantic import BaseModel, Field, field_validator, model_validator
from typing_extensions import Annotated
from enum import Enum
import openai


QuestionTypes = Enum('QuestionTypes', [('Multiple_choice_Questions', 1), ('Rating_Scale_Questions', 2), ('Yes_or_No_Questions', 3), ('Open_Ended_Questions', 4), ('Matrix_Questions', 5), ('Checkbox_Questions', 6), ('Dropdown_Questions', 7), ('Single_select_Questions', 8), ('Net_Promoter_Score_Questions', 9), ('Picture_Choice_Questions', 10), ('Slider_Questions', 11)])

class ScaleType(BaseModel):
    minimum: int
    maximum: int
    minimum_lable: str
    maximum_lable: str

class Question(BaseModel):
    question_id: int
    question_type: QuestionTypes 
    question_description: str
    options: List[str]
    statements: List[str]
    scale: ScaleType
    allow_other: bool

    @model_validator(mode="after")
    def validate_constraints(self):
        if self.question_type.value == 1: #multiple choice question
            self.allow_other = False
            self.scale = None
            self.statements = None
            if(len(self.options) < 2):
                raise ValueError("Multiple choice question must have more than 2 options.")
        if self.question_type.value == 3: #Yes/No question
            self.allow_other = False
            self.scale = None
            self.statements = None
            if(len(self.options) > 2):
                #change the type to Multiple choice question
                self.question_type = QuestionTypes.Multiple_choice_Questions                
        if self.question_type.value == 6: #check box question
            self.allow_other = True
            self.scale = None
            self.statements = None            
            if(len(self.options) < 2):
                raise ValueError("Checkbox questions must have more than 2 options.")
        if self.question_type.value == 8: #single select question
            self.allow_other = False
            self.scale = None
            self.statements = None            
            if(len(self.options) < 2): 
                raise ValueError("Single select question must have more than 2 options.")
        if self.question_type.value == 9: #Net promoter score questions
            self.allow_other = False
            self.scale.minimum = 0
            self.scale.maximum = 10
            if not len(self.scale.minimum_lable):
                raise ValueError("minimum_lable must have a description.")
            if not len(self.scale.maximum_lable):
                raise ValueError("maximum_lable must have a description.")

        return(self)  

class Section(BaseModel):
    section_title: str
    section_questions: List[Question]

class Survey(BaseModel):

    survey_title: str
    survey_introduction: str
    survey_sections: List[Section]
    survey_conclusion: str




if __name__ == '__main__':
    # create a chat completion using the openAI API
    response = openai.beta.chat.completions.parse(
        model = "gpt-4o-mini",
        messages=[
            {"role": "system", "content": "Create a survey questionaire out from the user description. Ensure completion.Let's think step by step."},
            {"role": "user", "content": "I want to create a survey on children playing habits."}
        ],
    response_format= Survey)
    
    survey_answ = response.choices[0].message

    #If the model refuses to respond, you will get a refusal message
    if (survey_answ.refusal):
        print(survey_answ.refusal)
    else:
        print(survey_answ.parsed)    
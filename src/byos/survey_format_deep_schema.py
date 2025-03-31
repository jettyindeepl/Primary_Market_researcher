from pydantic import BaseModel, ConfigDict, field_serializer, model_serializer, field_validator, ValidationInfo, Field
from typing import Union
from enum import Enum
from typing_extensions import Annotated
import json

class label(BaseModel):
    min_value: str
    max_value: str

class ScaleType(BaseModel):
    min: int
    max: int
    labels: label

class single_select_question_type(str, Enum):
    Single_Select_Question = "Single_Select_Question"

class Yes_or_No_Question_type(str, Enum):
    Yes_or_No_Question = "Yes_or_No_Question"

class Rating_Scale_Question_type(str, Enum):
    Rating_Scale_Question = "Rating_Scale_Question"

class Open_Ended_Question_type(str, Enum):
    Open_Ended_Question = "Open_Ended_Question"

class Matrix_Question_type(str, Enum):
    Matrix_Question = "Matrix_Question"

class Checkbox_Question_type(str, Enum):
    Checkbox_Question = "Checkbox_Question"

class Net_Promoter_Score_Question_type(str, Enum):
    Net_Promoter_Score_Question = "Net_Promoter_Score_Question"

class Slider_Question_type(str, Enum):
    Slider_Question = "Slider_Question"

class Single_Select_Questions(BaseModel):
    """ Single_Select_Question are a type of survey question that allows respondents to choose only one answer from a list of predefined options. 
    These questions are useful when you want to get a clear, singular response from each participant, such as when you're trying to determine a primary 
    choice, preference, or opinion."""
    qtype: single_select_question_type
    question: str
    options: list[str]

    @field_validator("options")
    def check_options(cls, options, info: ValidationInfo):
        if info.data.get("qtype") == "Single_Select_Question" and len(options) < 2:
            raise ValueError("Single_Select_Question must have at least 2 options")
        return options

    @field_validator("question")   
    def check_question(cls, question, info: ValidationInfo):
        if len(question) < 1:
            raise ValueError("Single_Select_Question must have a question")
        return question

class Yes_or_No_Questions(BaseModel):
    """Yes_or_No_Question: are a simple and effective way to gather clear, binary responses from survey respondents. These types of questions are straightforward and often 
    used to gauge agreement, presence/absence of a characteristic, or simple preferences. """
    qtype: Yes_or_No_Question_type
    question: str
    options: list[str]

    @field_validator("question")   
    def check_question(cls, question, info: ValidationInfo):
        if len(question) < 1:
            raise ValueError("Yes_or_No_Questions must have a question")
        return question
    
    @field_validator("options")
    def check_options(cls, options, info: ValidationInfo):
        if info.data.get("qtype") == "Yes_or_No_Question" and len(options) != 2:
            raise ValueError("Yes_or_No_Questions must only have 2 options and the options must be binary in nature. for example, ['Yes','No'] or ['True','False'] etc")
        return options
    
class Rating_Scale_Questions(BaseModel):
    """Rating_Scale_Question: are a type of survey question that allows respondents to provide a rating on a scale. This type of question is useful when you want to 
    gather feedback on a specific topic or measure the intensity of a respondent's opinion or experience. """
    qtype:Rating_Scale_Question_type
    question:str
    scale:ScaleType

    @field_validator("question")   
    def check_question(cls, question, info: ValidationInfo):
        if len(question) < 1:
            raise ValueError("Rating_Scale_Question must have a question")
        return question
    
    @field_validator("scale")
    def check_scale(cls, scale, info: ValidationInfo):
        if info.data.get("qtype") == "Rating_Scale_Question" and scale.min is None or scale.max is None or scale.labels is None:
            raise ValueError("Rating_Scale_Question must have the scale min value, scale max value and labels defined")
        if info.data.get("qtype") == "Rating_Scale_Question" and scale.min >= scale.max:
            raise ValueError("Rating_Scale_Question must have the scale min value less than the scale max value")
        return scale

class Open_Ended_Questions(BaseModel):
    """Open_Ended_Question: are a type of survey question that allows respondents to provide a free-form response. These questions are useful when you want to gather 
    detailed feedback, opinions, or ideas from respondents. """
    qtype:Open_Ended_Question_type
    question:str

    @field_validator("question")   
    def check_question(cls, question, info: ValidationInfo):
        if len(question) < 1:
            raise ValueError("Open_Ended_Question must have a question")
        return question
    
class Matrix_Questions(BaseModel):
    """Matrix_Question: are a type of survey question that allows respondents to provide multiple responses to a series of questions. This type of question is useful 
    when you want to gather feedback on multiple aspects of a single topic or measure the intensity of a respondent's opinion or experience across multiple dimensions.
    the multiple aspects/dimension are represented as statements and the response options are represented as options."""
    qtype:Matrix_Question_type
    question:str
    statements: list[str]
    options: list[str]

    @field_validator("question")   
    def check_question(cls, question, info: ValidationInfo):
        if len(question) < 1:
            raise ValueError("Matrix_Question must have a question")
        return question

    @field_validator("statements")
    def check_statements(cls, statements, info: ValidationInfo):
        if info.data.get("qtype") == "Matrix_Question" and len(statements) < 2:
            raise ValueError("Matrix_Question must have at least 2 statements.")
        return statements

    @field_validator("options")
    def check_options(cls, options, info: ValidationInfo):
        if info.data.get("qtype") == "Matrix_Question" and len(options) < 2:
            raise ValueError("Matrix_Question must have at least 2 options.")
        return options
    

class Checkbox_Questions(BaseModel):
    """Checkbox_Question: are a type of survey question that allows respondents to select multiple answers from a list of predefined options. This type of question is 
    useful when you want to gather feedback on multiple topics or allow respondents to select all answers that apply to them. """
    qtype:Checkbox_Question_type
    question:str
    options: list[str]

    @field_validator("question")   
    def check_question(cls, question, info: ValidationInfo):
        if len(question) < 1:
            raise ValueError("Checkbox_Question must have a question")
        return question

    @field_validator("options")
    def check_options(cls, options, info: ValidationInfo):
        if info.data.get("qtype") == "Checkbox_Question" and len(options) < 2:
            raise ValueError("Checkbox_Question must have at least 2 options.")
        return options
    
class Net_Promoter_Score_Questions(BaseModel):
    """Net_Promoter_Score_Question: are a type of survey question that allows respondents to rate their likelihood of recommending a product or service to others. This 
    type of question is useful when you want to measure customer loyalty and satisfaction. """
    qtype:Net_Promoter_Score_Question_type
    question:str
    scale:ScaleType

    @field_validator("question")   
    def check_question(cls, question, info: ValidationInfo):
        if len(question) < 1:
            raise ValueError("Net_Promoter_Score_Question must have a question")
        return question

    @field_validator("scale")
    def check_scale(cls, scale, info: ValidationInfo):
        if info.data.get("qtype") == "Net_Promoter_Score_Question" and scale.min is None or scale.max is None or scale.labels is None:
            raise ValueError("Net_Promoter_Score_Question must have the scale min value, scale max value and labels defined")
        if info.data.get("qtype") == "Net_Promoter_Score_Question" and scale.min >= scale.max:
            raise ValueError("Net_Promoter_Score_Question must have the scale min value less than the scale max value")
        return scale


class Slider_Questions(BaseModel):
    """Slider_Question: are a type of survey question that allows respondents to provide a rating on a scale using a slider control. This type of question is useful when 
    you want to gather feedback on a specific topic or measure the intensity of a respondent's opinion or experience. """
    qtype:Slider_Question_type
    question:str
    scale:ScaleType

    @field_validator("question")   
    def check_question(cls, question, info: ValidationInfo):
        if len(question) < 1:
            raise ValueError("Slider_Question must have a question")
        return question

    @field_validator("scale")
    def check_scale(cls, scale, info: ValidationInfo):
        if info.data.get("qtype") == "Slider_Question" and scale.min is None or scale.max is None or scale.labels is None:
            raise ValueError("Slider_Question must have the scale min value, scale max value and labels defined")
        if info.data.get("qtype") == "Slider_Question" and scale.min >= scale.max:
            raise ValueError("Slider_Question must have the scale min value less than the scale max value")
        return scale


class question(BaseModel):
    """ This is a schema for the question that is to be used for the generation of the surveys in the desired json format.
    the question contains a question id and a question. The id is a unique identifier for the question."""
    id: int
    question: Annotated[Union[Single_Select_Questions, Yes_or_No_Questions, Rating_Scale_Questions,Open_Ended_Questions,Matrix_Questions,Checkbox_Questions,Net_Promoter_Score_Questions,Slider_Questions], Field(alias='question')]

class section(BaseModel):
    """ This is a schema for the section that is to be used for the generation of the surveys in the desired json format.
    the section contains a section id, a section title and a list of questions. The section_id is a unique identifier for the section."""
    section_id: int
    section_title: str
    questions: list[question]

    @field_validator("section_title")
    def check_section_title(cls, section_title, info: ValidationInfo):
        if len(section_title) < 1:
            raise ValueError("Sections must have a section_title defined.")
        return section_title
    
    @field_validator("questions")
    def check_questions(cls, questions, info: ValidationInfo):
        if len(questions) < 1:
            raise ValueError("Sections must have at least one question.")
        return questions

class SurveyFormatDeepSchema(BaseModel):
    """ This is a schema for the survey format that is to be used for the generation of the surveys in the desired json format.
    the format contains a survey title, introduction, and a list of sections and each of the section contains a list of questions.
    the survey also contains a conclusion."""
    title: str
    introduction: str
    sections: list[section]
    conclusion: str
    
    @field_validator("title")
    def check_title(cls, title, info: ValidationInfo):
        if len(title) < 1:
            raise ValueError("A Survey should contain an adept title for the survey.")
        return title
    
    @field_validator("introduction")
    def check_introduction(cls, introduction, info: ValidationInfo):
        if len(introduction) < 1:
            raise ValueError("A Survey should contain an introduction for the survey and the introduction should be a brief description and purpose of the survey.")
        return introduction
    
    @field_validator("sections")
    def check_sections(cls, sections, info: ValidationInfo):
        if len(sections) < 2:
            raise ValueError("A Survey should contain at least 2 sections. Try to generate more sections related to the survey theme.")
        return sections

    @field_validator("conclusion")
    def check_conclusion(cls, conclusion, info: ValidationInfo):
        if len(conclusion) < 1:
            raise ValueError("A Survey should contain a conclusion for the survey and the conclusion should be a thank you note for the survey respondent.")
        return conclusion
    

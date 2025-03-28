from pydantic import BaseModel, ConfigDict, field_serializer, model_serializer, field_validator, ValidationInfo, Field
from typing import Union
from typing_extensions import Annotated
import json

class Single_Select_Question(BaseModel):
    """ Single_Select_Question are a type of survey question that allows respondents to choose only one answer from a list of predefined options. 
    These questions are useful when you want to get a clear, singular response from each participant, such as when you're trying to determine a primary 
    choice, preference, or opinion."""
    qtype: str = "Single_Select_Question"
    question: str
    options: list[str]
    description: str = None

    @field_validator("options")
    def check_options(cls, options, info: ValidationInfo):
        if len(options) < 2:
            raise ValueError("Single_Select_Question must have at least 2 options")
        return options

    @field_validator("question")   
    def check_question(cls, question, info: ValidationInfo):
        if len(question) < 1:
            raise ValueError("Single_Select_Question must have a question")
        return question

    @field_validator("qtype")
    def check_qtype(cls, qtype, info: ValidationInfo):
        if qtype != "Rating_Scale_Question":
            raise ValueError("Single_Select_Question must have the qtype= \"Rating_Scale_Question\"")
        return qtype 

class Yes_or_No_Questions(BaseModel):
    """Yes_or_No_Question: are a simple and effective way to gather clear, binary responses from survey respondents. These types of questions are straightforward and often 
    used to gauge agreement, presence/absence of a characteristic, or simple preferences. """
    qtype: str = "Yes_or_No_Question"
    question: str
    options: list[str]

    @field_validator("question")   
    def check_question(cls, question, info: ValidationInfo):
        if len(question) < 1:
            raise ValueError("Yes_or_No_Questions must have a question")
        return question

    @field_validator("qtype")
    def check_qtype(cls, qtype, info: ValidationInfo):
        if qtype != "Yes_or_No_Question":
            raise ValueError("Yes_or_No_Questions must have the qtype= \"Yes_or_No_Question\"")
        return qtype
    
    @field_validator("options")
    def check_options(cls, options, info: ValidationInfo):
        if len(options) != 2:
            raise ValueError("Yes_or_No_Questions must only have 2 options and the options must be binary in nature. for example, ['Yes','No'] or ['True','False'] etc")
        return options

class question(BaseModel):
    """ This is a schema for the question that is to be used for the generation of the surveys in the desired json format.
    the question contains a question id and a question. The question_id is a unique identifier for the question."""
    question_id: int
    question: Annotated[Union[Single_Select_Question, Yes_or_No_Questions], Field(alias='question')]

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
        if len(sections) < 1:
            raise ValueError("A Survey should contain at least one section.")
        return sections

    @field_validator("conclusion")
    def check_conclusion(cls, conclusion, info: ValidationInfo):
        if len(conclusion) < 1:
            raise ValueError("A Survey should contain a conclusion for the survey and the conclusion should be a thank you note for the survey respondent.")
        return conclusion
    
main_model_schema = SurveyFormatDeepSchema.model_json_schema()  # (1)!
print(json.dumps(main_model_schema, indent=2))  # (2)!
from flask import Flask, request, jsonify
from byos.byos import Byos
import json
import uuid
import os
from survey_creator_def import webSearch

app = Flask(__name__)

surveys = {}

@app.route("/", methods=["POST"])
def main():
    # Try to get the parameters from the JSON body
    try:
        data = request.get_json()  # Parse the incoming JSON

        object_id = data.get("object_id")
        
        #when object id is none then it means it is a new start to the survey generation task
        if object_id is None:
            task_description = data.get("user_prompt")
            file_path = data.get("file_path")

            if not task_description:
                return jsonify({"error": "Missing task description"}), 400            
            
            # Generate a unique UUID for the new object
            object_id = str(uuid.uuid4()) 

            #add an object in the list of surveys that are currently under process
            surveys[object_id] = Byos(task_description,file_path,object_id)
            
        else:
            #the user should have posted an answer to a question
            question = data.get("question")
            answer = data.get("user_prompt")

            #retrieve the object using the object_id
            surveys[object_id].add_to_qa_set({question:answer})

        #Check the count of items in qa_set and restrict the no of questions to the paramter setting
        while surveys[object_id].get_count_qa_set() < 3:
            #the next step is to trigger question generation
            question = surveys[object_id].genQuestion()

            #Now let's try to find an answer to the question
            data = surveys[object_id].getAnswer(question)

            #Answer found, do extract answer and pack it into the qa set
            if data["answer_found"] is True:
                answer = data["response"]
                surveys[object_id].add_to_qa_set({question:answer})
            else:
                #answer not found and hence, send the question to the user and ask for an answer
                response = {"object_id":object_id,
                            "question":question}
                return(response)

        if surveys[object_id].get_count_qa_set() >= 3:
            #generate web search 
            surveys[object_id].genWebSearch()

            #generate survey
            questionaire = surveys[object_id].genSurvey()
            questionaire_json = json.loads(questionaire)
            #convert qtype of the questions to blockids
            questionaire_json = surveys[object_id].convert_qtype(questionaire_json)
            response = {"object_id":object_id,
                             "question":questionaire_json}
            del surveys[object_id]
            return(response)
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    host = os.getenv("FLASK_RUN_HOST", "0.0.0.0")  # Default to 0.0.0.0
    port = int(os.getenv("FLASK_RUN_PORT", 5001))  # Default to 5000
    debug = os.getenv("FLASK_RUN_DEBUG", "True").lower() == "true"  # Default to True
    app.run(host=host, port=port, debug=debug)

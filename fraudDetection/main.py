from wsgiref import simple_server
from flask import Flask, request, render_template, jsonify, Response
import os
import logging
from flask_cors import CORS, cross_origin
from prediction_Validation_Insertion import pred_validation
from trainingModel import trainModel
from training_Validation_Insertion import train_validation
import flask_monitoringdashboard as dashboard
from predictFromModel import prediction
from json import JSONDecodeError

# Fix encoding issues
os.environ['LANG'] = 'en_US.UTF-8'
os.environ['LC_ALL'] = 'en_US.UTF-8'

# Initialize Flask app
app = Flask(__name__)
dashboard.bind(app)
CORS(app)

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@app.route("/", methods=['GET'])
@cross_origin()
def home():
    return render_template('index.html')

@app.route("/train", methods=['POST'])
@cross_origin()
def trainRouteClient():
    try:
        if request.content_type != "application/json":
            return Response("Error: Content-Type must be 'application/json'", status=415)

        req_data = request.get_json()
        logger.info(f"Request JSON Data: {req_data}")

        if req_data and "folderPath" in req_data:
            path = os.path.abspath(req_data["folderPath"])

            if not os.path.exists(path):
                return Response("Error: Folder path does not exist", status=400)

            # Perform training validation
            train_valObj = train_validation(path)
            train_valObj.train_validation()

            # Train the model
            trainModelObj = trainModel()
            trainModelObj.trainingModel()

            return Response("Training successful!", status=200)

        return Response("Error: 'folderPath' not provided in request body", status=400)

    except JSONDecodeError:
        return Response("Error: Invalid JSON format", status=400)
    except FileNotFoundError:
        return Response("Error: Folder path not found", status=404)
    except ValueError as e:
        return Response(f"ValueError Occurred: {str(e)}", status=500)
    except KeyError as e:
        return Response(f"KeyError Occurred: {str(e)}", status=500)
    except Exception as e:
        return Response(f"Error Occurred: {str(e)}", status=500)

# Run the app
port = int(os.getenv("PORT", 5001))
if __name__ == "__main__":
    app.run(port=port, debug=True)

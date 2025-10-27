import pickle
import os
import shutil

class File_Operation:
    """
    This class saves trained models and loads them for prediction.
    """
    def __init__(self, file_object, logger_object):
        self.file_object = file_object
        self.logger_object = logger_object
        self.model_directory = 'models/'

    def save_model(self, model, filename):
        """
        Save the trained model to a directory.
        """
        self.logger_object.log(self.file_object, 'Entered save_model method of File_Operation class')
        try:
            model_path = os.path.join(self.model_directory, filename)
            
            # Remove only the specific model directory
            if os.path.exists(model_path):
                shutil.rmtree(model_path)

            os.makedirs(model_path, exist_ok=True)

            model_file_path = os.path.join(model_path, filename + '.sav')
            with open(model_file_path, 'wb') as f:
                pickle.dump(model, f)

            self.logger_object.log(self.file_object, f'Model File {filename} saved successfully.')
            return 'success'
        
        except Exception as e:
            self.logger_object.log(self.file_object, f'Error in save_model: {str(e)}')
            raise Exception(f"Error in save_model: {str(e)}")

    def load_model(self, filename):
        """
        Load the saved model from a directory.
        """
        self.logger_object.log(self.file_object, 'Entered load_model method of File_Operation class')
        try:
            model_file_path = os.path.join(self.model_directory, filename, filename + ".sav")

            with open(model_file_path, 'rb') as f:
                model = pickle.load(f)

            self.logger_object.log(self.file_object, f'Model File {filename} loaded successfully.')
            return model

        except Exception as e:
            self.logger_object.log(self.file_object, f'Error in load_model: {str(e)}')
            raise Exception(f"Error in load_model: {str(e)}")

    def find_correct_model_file(self, cluster_number):
        """
        Select the correct model based on the cluster number.
        """
        self.logger_object.log(self.file_object, 'Entered find_correct_model_file method of File_Operation class')
        try:
            self.cluster_number = cluster_number
            self.folder_name = self.model_directory
            self.list_of_files = os.listdir(self.folder_name)

            self.model_name = None
            for file in self.list_of_files:
                if str(self.cluster_number) in file:
                    self.model_name = file
                    break  # Stop at the first match

            if self.model_name:
                self.model_name = self.model_name.split('.')[0]
                self.logger_object.log(self.file_object, f'Found model: {self.model_name}')
                return self.model_name
            else:
                raise Exception(f"No model found for cluster {self.cluster_number}")

        except Exception as e:
            self.logger_object.log(self.file_object, f'Error in find_correct_model_file: {str(e)}')
            raise Exception(f"Error in find_correct_model_file: {str(e)}")

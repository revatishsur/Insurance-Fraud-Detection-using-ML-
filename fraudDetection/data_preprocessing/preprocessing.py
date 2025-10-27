import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer  # Corrected import
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import RandomOverSampler

class Preprocessor:
    """
    This class shall be used to clean and transform the data before training.
    """

    def __init__(self, file_object, logger_object):
        self.file_object = file_object
        self.logger_object = logger_object

    def remove_unwanted_spaces(self, data):
        self.logger_object.log(self.file_object, 'Entered remove_unwanted_spaces method')
        try:
            df_without_spaces = data.apply(lambda x: x.str.strip() if x.dtype == "object" else x)
            self.logger_object.log(self.file_object, 'Unwanted spaces removal successful')
            return df_without_spaces
        except Exception as e:
            self.logger_object.log(self.file_object, f'Error in remove_unwanted_spaces: {str(e)}')
            raise Exception(str(e))

    def remove_columns(self, data, columns):
        self.logger_object.log(self.file_object, 'Entered remove_columns method')
        try:
            useful_data = data.drop(labels=columns, axis=1)
            self.logger_object.log(self.file_object, 'Column removal successful')
            return useful_data
        except Exception as e:
            self.logger_object.log(self.file_object, f'Error in remove_columns: {str(e)}')
            raise Exception(str(e))

    def separate_label_feature(self, data, label_column_name):
        self.logger_object.log(self.file_object, 'Entered separate_label_feature method')
        try:
            X = data.drop(labels=label_column_name, axis=1)
            Y = data[label_column_name]
            self.logger_object.log(self.file_object, 'Label separation successful')
            return X, Y
        except Exception as e:
            self.logger_object.log(self.file_object, f'Error in separate_label_feature: {str(e)}')
            raise Exception(str(e))

    def is_null_present(self, data):
        self.logger_object.log(self.file_object, 'Entered is_null_present method')
        try:
            null_present = data.isna().sum().any()
            cols_with_missing_values = data.columns[data.isna().any()].tolist()
            
            if null_present:
                data_with_null = pd.DataFrame({"columns": data.columns, "missing_values_count": data.isna().sum()})
                data_with_null.to_csv('preprocessing_data/null_values.csv', index=False)
            
            self.logger_object.log(self.file_object, 'Missing values check successful')
            return null_present, cols_with_missing_values
        except Exception as e:
            self.logger_object.log(self.file_object, f'Error in is_null_present: {str(e)}')
            raise Exception(str(e))

    def impute_missing_values(self, data, cols_with_missing_values):
        self.logger_object.log(self.file_object, 'Entered impute_missing_values method')
        try:
            imputer = SimpleImputer(strategy="most_frequent")  # Fixed CategoricalImputer issue
            for col in cols_with_missing_values:
                data[col] = imputer.fit_transform(data[[col]])  # Fit and transform the column
            self.logger_object.log(self.file_object, 'Imputing missing values successful')
            return data
        except Exception as e:
            self.logger_object.log(self.file_object, f'Error in impute_missing_values: {str(e)}')
            raise Exception(str(e))

    def scale_numerical_columns(self, data):
        self.logger_object.log(self.file_object, 'Entered scale_numerical_columns method')
        try:
            num_df = data.select_dtypes(include=[np.number])
            scaler = StandardScaler()
            scaled_data = scaler.fit_transform(num_df)
            scaled_df = pd.DataFrame(scaled_data, columns=num_df.columns, index=data.index)
            data.drop(columns=num_df.columns, inplace=True)
            data = pd.concat([scaled_df, data], axis=1)
            self.logger_object.log(self.file_object, 'Scaling numerical values successful')
            return data
        except Exception as e:
            self.logger_object.log(self.file_object, f'Error in scale_numerical_columns: {str(e)}')
            raise Exception(str(e))

    def encode_categorical_columns(self, data):
        self.logger_object.log(self.file_object, 'Entered encode_categorical_columns method')
        try:
            cat_df = data.select_dtypes(include=['object']).copy()
            mapping_dict = {
                'policy_csl': {'100/300': 1, '250/500': 2.5, '500/1000': 5},
                'insured_education_level': {'JD': 1, 'High School': 2, 'College': 3, 'Masters': 4, 'Associate': 5, 'MD': 6, 'PhD': 7},
                'incident_severity': {'Trivial Damage': 1, 'Minor Damage': 2, 'Major Damage': 3, 'Total Loss': 4},
                'insured_sex': {'FEMALE': 0, 'MALE': 1},
                'property_damage': {'NO': 0, 'YES': 1},
                'police_report_available': {'NO': 0, 'YES': 1},
            }

            for col, mapping in mapping_dict.items():
                if col in cat_df.columns:
                    cat_df[col] = cat_df[col].map(mapping)

            if 'fraud_reported' in cat_df.columns:
                cat_df['fraud_reported'] = cat_df['fraud_reported'].map({'N': 0, 'Y': 1})
                cols_to_drop = list(mapping_dict.keys()) + ['fraud_reported']
            else:
                cols_to_drop = list(mapping_dict.keys())

            cat_df = pd.get_dummies(cat_df, columns=[col for col in cat_df.columns if col not in cols_to_drop], drop_first=True)
            data.drop(columns=data.select_dtypes(include=['object']).columns, inplace=True)
            data = pd.concat([cat_df, data], axis=1)
            self.logger_object.log(self.file_object, 'Encoding categorical values successful')
            return data
        except Exception as e:
            self.logger_object.log(self.file_object, f'Error in encode_categorical_columns: {str(e)}')
            raise Exception(str(e))

    def handle_imbalanced_dataset(self, x, y):
        self.logger_object.log(self.file_object, 'Entered handle_imbalanced_dataset method')
        try:
            sampler = RandomOverSampler()
            x_resampled, y_resampled = sampler.fit_resample(x, y)
            self.logger_object.log(self.file_object, 'Dataset balancing successful')
            return x_resampled, y_resampled
        except Exception as e:
            self.logger_object.log(self.file_object, f'Error in handle_imbalanced_dataset: {str(e)}')
            raise Exception(str(e))

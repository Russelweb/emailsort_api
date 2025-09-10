from flask import Flask, render_template, request, jsonify
from flask_wtf import FlaskForm
from wtforms import TextAreaField, SubmitField
from wtforms.validators import DataRequired
import pickle

app = Flask(__name__)
app.secret_key = 'very_secret_key'  # Required for WTForms

# Load model and vectorizer
with open('email_sorting_model.pkl', 'rb') as model_file:
    model = pickle.load(model_file)

with open('vectorizer.pkl', 'rb') as vec_file:
    vectorizer = pickle.load(vec_file)

# Define form
class EmailForm(FlaskForm):
    email = TextAreaField('Email Content', validators=[DataRequired()])
    submit = SubmitField('Check')

@app.route('/', methods=['GET'])
def index():
    form = EmailForm()
    return render_template('index.html', form=form)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        form = EmailForm()
        if not form.validate_on_submit():
            return jsonify({'error': 'Invalid form data'}), 400

        email_text = form.email.data.strip()
        word_count = len(email_text.split())

        if email_text == '':
            return jsonify({
                'error': 'Please enter a valid email message',
                'word_count': 0
            }), 400

        features = vectorizer.transform([email_text])
        result = model.predict(features)[0]
        prediction = 'Ham (Not Spam)' if result == 1 else 'Spam'

        response = {
            'prediction': prediction,
            'word_count': word_count,
            'input_message': email_text,
            'message': 'Prediction completed successfully!'
        }

        return jsonify(response), 200

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)

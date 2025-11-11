from flask import Flask, render_template, request
import joblib

# Load saved model and vectorizer
model = joblib.load("C:\\Users\\jamak\\Desktop\\twiter\\twiter\\sentiment_model.pkl")
vectorizer = joblib.load("C:\\Users\\jamak\\Desktop\\twiter\\twiter\\vectorizer.pkl")


app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        comment = request.form['comment']
        # Preprocess comment
        import re
        comment_clean = re.sub(r"http\S+|@\w+|#|[^A-Za-z\s]", "", comment).lower().strip()
        comment_vec = vectorizer.transform([comment_clean])
        prediction = model.predict(comment_vec)[0]
        return render_template('result.html', comment=comment, prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)

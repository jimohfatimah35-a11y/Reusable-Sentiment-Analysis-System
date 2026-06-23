import joblib
from flask import Flask, request, render_template_string

# Load model and vectorizer
model = joblib.load("models/sentiment_model.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")

app = Flask(__name__)

HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>Reusable Sentiment Analysis System</title>

    <style>
        body{
            font-family: Arial, sans-serif;
            background-color:#f4f6f9;
            padding:40px;
        }

        .container{
            background:white;
            padding:30px;
            border-radius:10px;
            box-shadow:0px 0px 10px rgba(0,0,0,0.1);
            width:95%;
            margin:auto;
        }

        textarea{
            width:100%;
            padding:10px;
        }

        button{
            background:#007bff;
            color:white;
            padding:12px 20px;
            border:none;
            border-radius:5px;
            cursor:pointer;
        }

        button:hover{
            background:#0056b3;
        }

        .negative{
            color:red;
            font-weight:bold;
        }

        .neutral{
            color:orange;
            font-weight:bold;
        }

        .positive{
            color:green;
            font-weight:bold;
        }
    </style>
</head>

<body>

<div class="container">

<h1>Reusable Sentiment Analysis System</h1>

<h3>
Case Study: Public Opinions on School Fees Hikes in Nigerian Tertiary Institutions
</h3>

<p>
This system automatically analyzes textual opinions and predicts
whether the sentiment expressed is Positive, Neutral, or Negative.
The architecture is reusable and can be applied to other domains
such as product reviews, politics, entertainment, religion,
customer feedback, and marketing discussions.
</p>

<form method="POST">

<textarea
name="comment"
rows="10"
placeholder="Enter a tweet, review, opinion or comment here..."
></textarea>

<br><br>

<button type="submit">
Analyze Sentiment
</button>

</form>

{% if prediction %}

<hr>

<h2>Prediction Result</h2>

<p><strong>Input:</strong></p>

<p>{{ comment }}</p>

<h2>
Predicted Sentiment:
</h2>
<div style="padding:15px;
background:#f5f5f5;
border-radius:8px
margin-top:10px;">


<span class="
{% if prediction|lower == 'negative' %}
negative
{% elif prediction|lower == 'positive' %}
positive
{% else %}
neutral
{% endif %}
">
{{ prediction|title }}
</span>

</p>

<p>
<strong>Confidence:</strong>
{{ confidence }}%
</p>

{% endif %}

</div>

</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    comment = ""

    if request.method == "POST":

        comment = request.form["comment"]

        text_vector = vectorizer.transform([comment])

        prediction = model.predict(text_vector)[0]

        confidence = max(
            model.predict_proba(text_vector)[0]
        ) * 100

    return render_template_string(
        HTML,
        prediction=prediction,
        comment=comment,
        confidence=round(confidence,2) if prediction else None
    )

if __name__ == "__main__":
    app.run(debug=True)

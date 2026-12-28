from flask import Flask, render_template, request
import joblib
import requests
from bs4 import BeautifulSoup
import re
from pathlib import Path
from urllib.parse import urlparse
import ipaddress
import socket

app = Flask(__name__)


BASE_DIR = Path(__file__).resolve().parent

model = joblib.load(BASE_DIR / "model1.pkl")
vectorizer = joblib.load(BASE_DIR / "vectorizer1.pkl")

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text

def is_safe_url(url):
    try:
        parsed = urlparse(url)

        # Allow only HTTP and HTTPS
        if parsed.scheme not in ["http", "https"]:
            return False

        # Check whether hostname exists
        hostname = parsed.hostname
        if not hostname:
            return False

        # Reject localhost
        if hostname.lower() == "localhost":
            return False

        # Resolve hostname into IP addresses
        ip_addresses = socket.getaddrinfo(hostname, None)

        for address in ip_addresses:
            ip = ipaddress.ip_address(address[4][0])

            # Reject private, loopback and reserved IPs
            if not ip.is_global:
                return False

        return True

    except (ValueError, socket.gaierror, OSError):
        return False

def extract_text_from_url(url):
    response = None

    try:
        if not is_safe_url(url):
            return None
    
        headers = {"User-Agent": "Mozilla/5.0"}
        response = requests.get(
                                url,
                                headers=headers,
                                timeout=5,
                                allow_redirects=False,
                                stream=True
                            )
        # Reject redirects
        if 300 <= response.status_code < 400:
            response.close()
            return None

        # Raise an error for unsuccessful HTTP responses
        response.raise_for_status()

        # Limit downloaded webpage content to 2 MB
        max_size = 2 * 1024 * 1024
        content = bytearray()

        for chunk in response.iter_content(chunk_size=8192):
            if not chunk:
                continue

            content.extend(chunk)

            if len(content) > max_size:
                response.close()
                return None

        response.close()

        soup = BeautifulSoup(bytes(content), "html.parser")

        for script in soup(["script", "style"]):
            script.extract()

        paragraphs = soup.find_all("p")
        text = " ".join([p.get_text() for p in paragraphs])

        return text.strip()

    except requests.RequestException as error:
        print(f"URL request failed: {error}")
        return None

    finally:
        if response is not None:
            response.close()

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    text_data = request.form.get("text_data")
    url_data = request.form.get("url_data")

    # Decide input type
    if url_data and url_data.strip() != "":
        text = extract_text_from_url(url_data)

        if not text or len(text) < 50:
            return render_template("index.html",
                                   prediction_text=" Could not extract content from URL")

    elif text_data and text_data.strip() != "":
        text = text_data

    else:
        return render_template("index.html",
                               prediction_text=" Please enter text or URL")

    
    cleaned = clean_text(text)
    vector = vectorizer.transform([cleaned])
    prediction = model.predict(vector)[0]

   
    try:
        prob = model.predict_proba(vector)[0]
        confidence = max(prob) * 100
        confidence_text = f"{confidence:.2f}%"
    except (AttributeError, NotImplementedError):
        confidence_text = "N/A"

    result = " Fake News" if prediction == 0 else " Real News"

    return render_template("index.html",
                           prediction_text=result,
                           confidence=confidence_text)

if __name__ == "__main__":
    app.run(debug=False)
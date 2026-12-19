# 🌿 AI-Powered Plant Disease Detection Application

An intelligent Plant Disease Detection application developed using FastAPI, Bootstrap, and OpenAI's GPT-4.1-mini multimodal language model to identify potential plant diseases through image analysis.

The application enables users to upload images of affected plant leaves and utilizes the OpenAI API to analyze visible symptoms, identify potential diseases, explain possible causes, and provide agricultural recommendations.

Prompt engineering techniques, including structured system messages, user messages, and predefined response guidelines, are implemented to improve the relevance, consistency, and organization of AI-generated disease assessments.

The project demonstrates the practical application of Generative AI, multimodal large language models, computer vision capabilities, prompt engineering, and full-stack web development in agriculture.

## 🚀 Features

- AI-powered plant disease detection
- Plant leaf image upload
- Intelligent image analysis
- OpenAI API integration
- GPT-4.1-mini multimodal model
- Plant disease identification
- Visible symptom analysis
- Potential disease cause identification
- Disease prevention recommendations
- Structured AI-generated responses
- Prompt engineering implementation
- System and user message configuration
- Predefined AI response guidelines
- FastAPI backend integration
- Bootstrap responsive user interface
- Agricultural decision-support capabilities

## 🎯 Project Objectives

- Develop an intelligent application for plant disease identification.
- Utilize multimodal large language models for plant leaf image analysis.
- Integrate OpenAI's GPT-4.1-mini model for disease assessment.
- Implement prompt engineering to guide AI-generated responses.
- Provide educational information about plant diseases and their symptoms.
- Support farmers in identifying potential crop health problems.
- Develop a responsive and user-friendly web interface.
- Demonstrate the application of Generative AI in precision agriculture.
- Reduce dependence on conventional manual disease identification methods.

## 🏗️ Technologies Used

| Technology         | Purpose                                           |
| ------------------ | ------------------------------------------------- |
| Python             | Backend programming                               |
| FastAPI            | Web application and REST API development          |
| OpenAI API         | Generative AI integration                         |
| GPT-4.1-mini       | Multimodal image analysis and response generation |
| Prompt Engineering | AI behavior and response optimization             |
| Bootstrap          | Responsive frontend development                   |
| HTML               | Web page structure                                |
| CSS                | User interface styling                            |
| Jinja2             | Dynamic HTML template rendering                   |
| Uvicorn            | ASGI application server                           |
| Base64             | Image encoding for API transmission               |
| Python-dotenv      | Environment variable management                   |
| GitHub             | Source code management                            |

## 🧠 Generative AI Integration

The application utilizes OpenAI's GPT-4.1-mini model to analyze uploaded plant leaf images and generate contextually relevant disease assessments.

Unlike conventional plant disease classification systems that require training a Convolutional Neural Network (CNN) on predefined disease datasets, this application leverages the image understanding and natural language generation capabilities of a pretrained multimodal large language model.

The model analyzes visible plant leaf characteristics, including:

- Leaf discoloration
- Yellowing of leaves
- Brown and black spots
- Fungal growth patterns
- Leaf deformation
- Damaged leaf edges
- Wilting symptoms
- Lesions
- Unusual pigmentation
- Visible signs of nutrient deficiencies

The AI model generates a structured assessment based on the visible characteristics of the uploaded image.

## 🤖 GPT-4.1-mini Model

GPT-4.1-mini is a multimodal language model capable of processing text and image inputs and generating natural language responses.

The model is utilized in the application for:

- Plant leaf image interpretation
- Visual symptom identification
- Potential disease classification
- Agricultural knowledge generation
- Disease symptom explanation
- Possible cause identification
- Prevention recommendations
- Structured response generation

### Benefits of Using GPT-4.1-mini

- Supports multimodal input processing.
- Combines image analysis with natural language understanding.
- Does not require application-specific model training.
- Supports flexible prompt-based instructions.
- Generates detailed and contextually relevant explanations.
- Simplifies integration through the OpenAI API.
- Supports rapid AI application development.

## 📝 Prompt Engineering

Prompt engineering is a core component of the application.

Structured prompts are designed to guide the AI model in analyzing uploaded plant leaf images and generating relevant, consistent, and organized responses.

The prompt architecture consists of three major components.

### 1. System Message

The system message defines the role, behavior, responsibilities, and response guidelines of the AI model.

Example system prompt:

```python
SYSTEM_PROMPT = """
You are an agricultural AI assistant specializing
in plant pathology and crop disease identification.

Your responsibility is to analyze uploaded plant
leaf images and identify potential plant diseases
based on visible symptoms.

Provide clear, structured, and educational
information about the affected plant.
    Examine the uploaded plant leaf image.

    Identify:
    1. Plant name
    2. Most likely disease
    3. Causative organism
    4. Visible symptoms
    5. Recommended treatment
    6. Prevention measures

    If the image is unclear, healthy, or not a plant,
    say so. Do not invent a disease.

    Explain uncertainty and possible alternative
    diagnoses where appropriate.

    Only recommend pesticides approved for the
    relevant crop and location, if known.
    Do not invent product registration or dosage.

    Return valid JSON using exactly these keys:
    plant, disease, cause, symptoms,
    treatment, prevention, confidence_note

    The symptoms, treatment and prevention values
    should be arrays of strings.
    All other values should be strings.
"""
```

### 2. User Message

The user message provides the specific instruction associated with the uploaded plant leaf image.

```python
USER_PROMPT = """
Analyze the uploaded plant leaf image.

Identify any visible signs of plant disease,
explain the potential disease and its symptoms,
describe possible causes, and provide appropriate
management and prevention recommendations.

Present the response in a clear and structured
format.
"""
```

The user message is submitted alongside the uploaded image to the multimodal language model.

### 3. Response Guidelines

Predefined guidelines help ensure that AI-generated responses remain relevant to agricultural disease assessment.

Example response guidelines include:

- Analyze only observable plant characteristics.
- Identify potential diseases based on visible symptoms.
- Provide clear and understandable explanations.
- Distinguish visible observations from possible causes.
- Avoid unsupported disease classifications.
- Communicate uncertainty when necessary.
- Provide practical agricultural recommendations.
- Avoid unrelated responses.
- Request clearer images when image quality is insufficient.
- Recommend expert assessment for uncertain or severe conditions.

## 🔑 OpenAI API Integration

The OpenAI API connects the FastAPI backend with the GPT-4.1-mini model.

### Initialize the OpenAI Client

```python
import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    api_key=os.environ["OPENAI_API_KEY"]
)
```

### Image Encoding

Uploaded plant leaf images can be converted into Base64 format before being transmitted to the OpenAI API.

```python
import base64

def encode_image(image_bytes):

    return base64.b64encode(
        image_bytes
    ).decode("utf-8")
```

### Plant Disease Analysis

Example implementation using the OpenAI Chat Completions API:

```python
def analyze_plant_disease(image_bytes, content_type):

    encoded_image = encode_image(image_bytes)

    response = client.chat.completions.create(
        model="gpt-4.1-mini",

        messages=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": USER_PROMPT
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": (
                                f"data:{content_type};"
                                f"base64,{encoded_image}"
                            )
                        }
                    }
                ]
            }
        ],

        temperature=0.2,
        max_completion_tokens=1500
    )

    return response.choices[0].message.content
```

The model processes both the uploaded image and the structured text instructions before generating a disease assessment.

## 🌐 FastAPI Backend Development

FastAPI provides the backend infrastructure for handling image uploads, processing user requests, communicating with the OpenAI API, and returning AI-generated disease assessments.

### Backend Responsibilities

- Receive uploaded plant leaf images.
- Validate uploaded image files.
- Process image data.
- Encode images into Base64 format.
- Configure system and user messages.
- Communicate with the OpenAI API.
- Retrieve AI-generated responses.
- Handle application errors.
- Return disease assessment results.
- Support frontend and backend integration.

### Example FastAPI Endpoint

```python
from fastapi import FastAPI, UploadFile, File
from fastapi import HTTPException

app = FastAPI(
    title="AI Plant Disease Detection API",
    description="Plant disease analysis using GPT-4.1-mini",
    version="1.0.0"
)

@app.post("/predict")
def predict_disease(
    file: UploadFile = File(...)
):

    allowed_types = [
        "image/jpeg",
        "image/png",
        "image/webp"
    ]

    if file.content_type not in allowed_types:

        raise HTTPException(
            status_code=400,
            detail="Unsupported image format"
        )

    image_bytes = file.file.read(
        5 * 1024 * 1024 + 1
    )

    if not image_bytes:

        raise HTTPException(
            status_code=400,
            detail="Empty image file"
        )

    if len(image_bytes) > 5 * 1024 * 1024:

        raise HTTPException(
            status_code=413,
            detail="Image exceeds the 5 MB limit"
        )

    result = analyze_plant_disease(
        image_bytes,
        file.content_type
    )

    return {
        "filename": file.filename,
        "analysis": result
    }
```

Production implementations should additionally validate actual image contents, handle upstream API errors, and implement request rate limiting.

## 🎨 Bootstrap Frontend Development

Bootstrap is utilized to develop a responsive and user-friendly web interface for the Plant Disease Detection application.

The frontend enables users to upload plant leaf images and view AI-generated disease assessment results.

### User Interface Features

- Responsive web application layout
- Plant leaf image upload form
- Disease detection button
- Structured disease assessment display
- Mobile-friendly interface
- User-friendly navigation
- Agricultural-themed application design

### Example Image Upload Form

```html
<div class="container mt-5">

    <div class="card shadow p-4">

        <h2 class="text-success text-center">
            AI Plant Disease Detection
        </h2>

        <p class="text-muted text-center">
            Upload a plant leaf image for AI analysis.
        </p>

        <form
            action="/predict"
            method="POST"
            enctype="multipart/form-data"
        >

            <div class="mb-3">

                <label class="form-label">
                    Upload Plant Leaf Image
                </label>

                <input
                    type="file"
                    name="file"
                    class="form-control"
                    accept="image/jpeg,image/png,image/webp"
                    required
                >

            </div>

            <button
                type="submit"
                class="btn btn-success w-100"
            >
                Detect Plant Disease
            </button>

        </form>

    </div>

</div>
```

This example submits the image to the prediction endpoint. A template-rendering endpoint or JavaScript integration can be used to display the returned assessment within the Bootstrap interface.

## 🔄 Application Workflow

1. The user visits the Plant Disease Detection application.
2. The user uploads an image of an affected plant leaf.
3. The FastAPI backend receives the uploaded image.
4. The application validates the image file.
5. The image is converted into Base64 format.
6. The system message and user message are prepared.
7. Predefined response guidelines are incorporated into the prompt.
8. The image and structured prompts are submitted to the OpenAI API.
9. GPT-4.1-mini analyzes the uploaded plant leaf image.
10. The model identifies visible symptoms and potential diseases.
11. The model generates a structured disease assessment.
12. FastAPI retrieves the generated response.
13. The disease assessment is displayed through the Bootstrap interface.
14. The user reviews the potential disease, symptoms, causes, and recommendations.

## 🏛️ System Architecture

```text
                   User / Farmer
                         │
                         ▼
                Bootstrap Web Interface
                         │
                         ▼
                 Plant Leaf Image Upload
                         │
                         ▼
                   FastAPI Backend
                         │
                         ▼
                   Image Validation
                         │
                         ▼
                  Base64 Image Encoding
                         │
                         ▼
                   Prompt Engineering
                         │
              ┌──────────┼──────────┐
              ▼          ▼          ▼
           System       User      Response
           Message     Message    Guidelines
              │          │          │
              └──────────┼──────────┘
                         ▼
                     OpenAI API
                         │
                         ▼
                   GPT-4.1-mini
                         │
                         ▼
               Multimodal Image Analysis
                         │
                         ▼
              Potential Disease Assessment
                         │
              ┌──────────┼──────────┐
              ▼          ▼          ▼
           Disease    Symptoms    Possible
            Name                  Causes
              │          │          │
              └──────────┼──────────┘
                         ▼
              Management and Prevention
                   Recommendations
                         │
                         ▼
                  FastAPI Response
                         │
                         ▼
                Bootstrap Web Interface
```

## 📋 Example Disease Assessment

The following illustrates a possible AI-generated response for an uploaded tomato leaf image.

| Assessment        | Result                                                                               |
| ----------------- | ------------------------------------------------------------------------------------ |
| Plant             | Tomato                                                                               |
| Potential Disease | Early Blight                                                                         |
| Possible Pathogen | Alternaria species                                                                   |
| Visible Symptoms  | Brown leaf spots, concentric rings, and yellowing                                    |
| Possible Causes   | Fungal infection and environmental conditions favorable to disease development       |
| Management        | Remove affected plant debris, improve airflow, and seek agricultural guidance        |
| Prevention        | Crop rotation, field sanitation, appropriate plant spacing, and reduced leaf wetness |

### Example AI-Generated Response

**Potential Disease:** Tomato Early Blight

**Disease Description:**

Early blight is a fungal disease that commonly affects tomato plants. It can cause leaf damage, premature leaf loss, and reduced crop productivity.

**Visible Symptoms:**

- Brown or dark circular spots
- Concentric rings within affected areas
- Yellowing around leaf lesions
- Progressive leaf deterioration

**Possible Causes:**

- Fungal infection
- Prolonged leaf wetness
- High humidity
- Infected plant debris

**Management Recommendations:**

- Remove affected plant debris appropriately.
- Improve air circulation between plants.
- Avoid unnecessary overhead irrigation.
- Consult an agricultural specialist for appropriate disease management options.

**Prevention Strategies:**

- Practice crop rotation.
- Maintain proper plant spacing.
- Use healthy planting materials.
- Maintain good farm sanitation.
- Monitor crops regularly for early signs of disease.

**Assessment Limitation:** The visible symptoms may overlap with other plant diseases. Professional assessment or laboratory testing may be required to confirm the disease.

## 🌐 Application API Endpoints

Illustrative API endpoints:

| Method | Endpoint        | Description                           |
| ------ | --------------- | ------------------------------------- |
| GET    | `/`             | Plant Disease Detection homepage      |
| POST   | `/predict`      | Upload and analyze a plant leaf image |
| GET    | `/docs`         | Interactive Swagger API documentation |
| GET    | `/redoc`        | ReDoc API documentation               |
| GET    | `/openapi.json` | OpenAPI schema                        |

### Example API Response

```json
{
    "filename": "tomato_leaf.jpg",
    "analysis": "The uploaded tomato leaf displays brown spots and yellowing consistent with possible early blight. Further agricultural assessment is recommended to confirm the disease."
}
```

## 📁 Project Structure

Illustrative project structure:

```text
disease_detection_app/
│
├── main.py
├── requirements.txt
├── .env
├── .env.example
├── .gitignore
├── README.md
│
├── services/
│   ├── __init__.py
│   └── openai_service.py
│
├── prompts/
│   ├── __init__.py
│   ├── system_prompt.py
│   ├── user_prompt.py
│   └── guidelines.py
│
├── templates/
│   ├── base.html
│   ├── index.html
│   └── result.html
│
├── static/
│   ├── css/
│   │   └── style.css
│   ├── js/
│   │   └── script.js
│   └── images/
│
└── tests/
    └── test_api.py
```

## ⚙️ Installation and Configuration

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/disease_detection_app.git

cd disease_detection_app
```

### 2. Create a Virtual Environment

```bash
python -m venv env
```

Activate the virtual environment on Windows:

```bash
env\Scripts\activate
```

On Linux/macOS:

```bash
source env/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

Alternatively:

```bash
pip install fastapi uvicorn openai python-dotenv python-multipart jinja2 pillow
```

### Example requirements.txt

```text
fastapi
uvicorn
openai
python-dotenv
python-multipart
jinja2
pillow
```

## 🔐 Environment Variables

Create a `.env` file in the project root directory.

```env
OPENAI_API_KEY=your_openai_api_key
```

An OpenAI API key can be obtained from:

[https://platform.openai.com/](https://platform.openai.com/)

### Configure .gitignore

```text
.env
env/
venv/
__pycache__/
*.pyc
uploads/
```

Sensitive API credentials should never be committed to GitHub.

## ▶️ Running the Application

Start the FastAPI application using Uvicorn.

```bash
uvicorn main:app --reload
```

### Web Application

```text
http://127.0.0.1:8000/
```

### Swagger API Documentation

```text
http://127.0.0.1:8000/docs
```

### ReDoc API Documentation

```text
http://127.0.0.1:8000/redoc
```

## 🧪 API Testing

The Plant Disease Detection API can be tested using Swagger UI, Postman, cURL, or Python Requests.

### Testing with Postman

**Method:** POST

**URL:**

```text
http://127.0.0.1:8000/predict
```

Under the Body tab, select `form-data`.

| Key  | Type | Value                     |
| ---- | ---- | ------------------------- |
| file | File | Upload a plant leaf image |

Send the request to retrieve the AI-generated disease assessment.

### Testing with Python

```python
import requests

url = "http://127.0.0.1:8000/predict"

with open("tomato_leaf.jpg", "rb") as image:

    files = {
        "file": (
            "tomato_leaf.jpg",
            image,
            "image/jpeg"
        )
    }

    response = requests.post(
        url,
        files=files,
        timeout=120
    )

response.raise_for_status()

print(response.json())
```

## 🔬 Traditional CNN vs Multimodal Generative AI

| Feature                       | Traditional CNN                      | GPT-4.1-mini                                 |
| ----------------------------- | ------------------------------------ | -------------------------------------------- |
| Custom model training         | Typically required                   | Not required for this application            |
| Labeled training dataset      | Typically required                   | Not required for basic API integration       |
| Image classification          | Supported                            | Supported through image understanding        |
| Natural language explanations | Requires additional components       | Supported                                    |
| Prompt engineering            | Not typically required               | Supported                                    |
| Disease categories            | Usually predefined                   | Flexible, but predictions require validation |
| Disease symptom explanation   | Requires additional logic            | Supported                                    |
| Prevention recommendations    | Requires a separate knowledge system | Can generate recommendations                 |
| Internet dependency           | Can operate offline                  | Requires API connectivity                    |
| Model evaluation              | Required                             | Also required for reliable agricultural use  |

The multimodal Generative AI approach simplifies application development by combining visual understanding and natural language response generation within a single model.

## 🛡️ Security and Responsible AI

Recommended security and responsible AI practices include:

- Secure OpenAI API key management
- Image file validation
- Image upload size restrictions
- Server-side request validation
- API rate limiting
- Secure error handling
- Protection against unauthorized API usage
- Prevention of unnecessary image storage
- Prompt injection protection
- Clear communication of prediction uncertainty
- Avoidance of unsupported agricultural claims
- Professional verification of disease assessments

## 📈 Business and Agricultural Benefits

- Supports early identification of potential plant diseases.
- Improves access to agricultural disease information.
- Supports farmers in making informed crop management decisions.
- Reduces dependence on conventional manual information searches.
- Provides accessible explanations of plant disease symptoms.
- Supports preventive crop management practices.
- Simplifies agricultural knowledge retrieval.
- Supports precision agriculture initiatives.
- Provides a foundation for intelligent agricultural advisory systems.
- Demonstrates the application of Generative AI in agricultural automation.

## 🏆 Project Achievements

- Developed an AI-powered Plant Disease Detection application using FastAPI and Bootstrap.
- Integrated OpenAI's GPT-4.1-mini multimodal language model.
- Implemented plant leaf image upload and AI-powered image analysis.
- Applied prompt engineering techniques to guide disease identification and response generation.
- Implemented structured system messages and user messages.
- Developed predefined guidelines to improve AI response consistency.
- Leveraged pretrained multimodal AI capabilities without training a custom CNN.
- Integrated visual symptom analysis with natural language explanations.
- Developed a responsive web interface for agricultural disease assessment.
- Demonstrated practical expertise in Generative AI, multimodal AI, prompt engineering, API integration, and full-stack web development.

## 🌍 Potential Use Cases

- Smart farming applications
- Precision agriculture
- Crop disease identification
- Agricultural advisory platforms
- Farm management systems
- Agricultural extension services
- Plant health monitoring
- Agricultural research
- Crop protection platforms
- Agricultural educational applications
- AI-powered farming assistants

## ⚠️ Application Limitations

The application provides preliminary AI-generated plant disease assessments based on uploaded images.

Prediction reliability may be affected by image quality, lighting conditions, overlapping disease symptoms, plant species, and the limitations of the underlying AI model.

The application should support, rather than replace, professional agricultural assessment and laboratory disease identification.

## 👨‍💻 Author

**AI/ML Engineer & Django Developer**

Specializing in Python, Generative AI, Agentic AI, Large Language Models, Multimodal AI, Prompt Engineering, Machine Learning, Deep Learning, Django, Django REST Framework, FastAPI, PostgreSQL, Docker, AWS, and intelligent business process automation.

**GitHub:** [https://github.com/ayoobas](https://github.com/ayoobas)

## 📌 Conclusion

The AI-Powered Plant Disease Detection Application demonstrates the practical application of Generative AI, multimodal large language models, prompt engineering, and full-stack web development in agriculture.

By integrating OpenAI's GPT-4.1-mini model with FastAPI and Bootstrap, the application provides an intelligent platform for analyzing plant leaf images, identifying potential diseases, explaining visible symptoms, and generating agricultural recommendations.

The implementation of structured system messages, user messages, and predefined response guidelines demonstrates how prompt engineering can guide AI behavior and improve response consistency.

The project establishes a foundation for intelligent agricultural advisory systems, precision agriculture, crop health monitoring, and AI-powered agricultural decision support.

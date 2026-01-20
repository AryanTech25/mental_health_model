import joblib
import gradio as gr
from fastapi import FastAPI

# Load trained ML model
model = joblib.load("stress_model.pkl")

# FastAPI app
app = FastAPI()

@app.get("/")
def home():
    return {"message": "Mental Health API is running"}

# Prediction function with better output
def predict_stress(text):
    prediction = model.predict([text])[0]

    if prediction == "LOW":
        emoji = "🟢"
        color = "#2ecc71"
        advice = "You seem emotionally stable. Keep maintaining healthy habits like rest, exercise, and social connection."

    elif prediction == "MEDIUM":
        emoji = "🟡"
        color = "#f1c40f"
        advice = (
            "You may be experiencing stress.\n\n"
            "Try relaxation techniques, take short breaks, and talk to someone you trust."
        )

    else:  # HIGH
        emoji = "🔴"
        color = "#e74c3c"
        advice = (
            "You appear to be under high emotional distress.\n\n"
            "📞 **Please seek help immediately if you feel unsafe:**\n"
            "- India Mental Health Helpline: **14416**\n"
            "- AASRA Helpline: **+91-9820466726**\n"
            "- Emergency Services: **112**"
        )

    return f"""
### {emoji} Stress Level: **{prediction}**

<div style="padding:14px; border-radius:10px; background-color:{color}; color:white; font-size:16px;">
<b>Guidance:</b><br>{advice}
</div>

---

⚠️ **Disclaimer**  
This AI tool is for **mental health awareness only**.  
It does **NOT** diagnose or treat any mental health condition.
"""

# Gradio UI
gradio_ui = gr.Interface(
    fn=predict_stress,
    inputs=gr.Textbox(
        lines=4,
        placeholder="Describe how you are feeling..."
    ),
    outputs=gr.Markdown(),
    title="AI Mental Health Awareness Tool",
    description="An AI-based tool to raise mental health awareness using ML (No diagnosis)."
)

# Mount Gradio on FastAPI
app = gr.mount_gradio_app(app, gradio_ui, path="/ui")

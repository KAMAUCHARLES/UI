import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import numpy as np
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

# ============================================
# Page configuration
# ============================================
st.set_page_config(
page_title="PneumoAI - Pneumonia Detection for Kenya",
page_icon="🫁",
layout="wide"
)

# ============================================
# Title and description
# ============================================
st.title("🫁 PneumoAI - AI-Assisted Pneumonia Detection")
st.markdown("""
### A Second Reader for Every County Hospital in Kenya
Upload a chest X-ray and get an AI-powered second opinion with explainable heatmaps.
""")

st.markdown("---")

# ============================================
# Sidebar information
# ============================================
with st.sidebar:
st.header("📋 About")
st.markdown("""
**PneumoAI** helps clinical officers in Kenyan county hospitals detect pneumonia from chest X-rays.

**Key Features:**
- 🚀 Immediate results (< 30 seconds)
- 🔥 Heatmap shows where the model is looking
- 📱 Works offline (no internet needed)
- 🇰🇪 Designed for Kenyan healthcare settings

**Model Performance:**
- Sensitivity: 99.2% (catches almost all pneumonia)
- Specificity: 71.4%
- Accuracy: 88.8%
""")

st.markdown("---")
st.caption("⚠️ This is an AI assistant. Final diagnosis must be made by a qualified clinician.")

# ============================================
# Load model (cached for performance)
# ============================================
@st.cache_resource
def load_model():
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = models.resnet18(pretrained=False)
model.fc = nn.Linear(512, 2)
model.load_state_dict(torch.load('pneumonia_model_corrected.pth', map_location=device))
model.to(device)
model.eval()
return model, device

# ============================================
# Preprocessing function
# ============================================
def preprocess_image(image):
transform = transforms.Compose([
transforms.Resize((224, 224)),
transforms.ToTensor(),
transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])
return transform(image).unsqueeze(0)



# ============================================
# Grad-CAM heatmap generator
# ============================================
def generate_heatmap(model, input_tensor, target_class, device):
target_layers = [model.layer4[-1]]
cam = GradCAM(model=model, target_layers=target_layers)

# Convert tensor to numpy for heatmap overlay
img_np = input_tensor.squeeze().cpu().numpy().transpose(1, 2, 0)
mean = np.array([0.485, 0.456, 0.406])
std = np.array([0.229, 0.224, 0.225])
img_np = img_np * std + mean
img_np = np.clip(img_np, 0, 1)

# Create target for the predicted class
targets = [ClassifierOutputTarget(target_class)]

# Generate heatmap
grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
grayscale_cam = grayscale_cam[0, :]
visualization = show_cam_on_image(img_np, grayscale_cam, use_rgb=True)
return visualization

# ============================================
# Main app
# ============================================
# Load model
with st.spinner("Loading PneumoAI model..."):
model, device = load_model()
st.success("✅ Model loaded successfully!")

# File uploader
uploaded_file = st.file_uploader(
"Choose a chest X-ray image...",
type=["jpg", "jpeg", "png"],
help="Upload a digital chest X-ray or a photo of a printed X-ray"
)

if uploaded_file is not None:
# Read and display image
image = Image.open(uploaded_file).convert('RGB')

col1, col2 = st.columns(2)

with col1:
st.subheader("📸 Uploaded X-ray")
st.image(image) # Fixed: removed width parameter

# Analyze button
if st.button("🔍 Analyze X-ray", type="primary"):
with st.spinner("Analyzing... This may take a few seconds."):
# Preprocess
input_tensor = preprocess_image(image)
input_tensor = input_tensor.to(device)

# Get prediction
with torch.no_grad():
outputs = model(input_tensor)
probabilities = torch.softmax(outputs, dim=1)
confidence, pred_class = torch.max(probabilities, 1)
confidence = confidence.item()
pred_class = pred_class.item




# Display results
with col2:
st.subheader("📊 Results")

if pred_class == 1:
st.error(f"⚠️ **PNEUMONIA DETECTED**")
st.metric("Confidence", f"{confidence:.2%}")
st.warning("🔴 The model suggests pneumonia. Please correlate clinically.")
else:
st.success(f"✅ **NORMAL**")
st.metric("Confidence", f"{confidence:.2%}")
st.info("🟢 No pneumonia detected. Continue with clinical assessment.")

# Generate and display heatmap
st.subheader("🔥 Explainability Heatmap")
st.caption("The red/yellow areas show where the model focused to make its decision.")

try:
heatmap = generate_heatmap(model, input_tensor, pred_class, device)
st.image(heatmap) # Fixed: removed width parameter
except Exception as e:
st.error(f"Could not generate heatmap: {e}")

# Additional information
st.markdown("---")
st.subheader("📖 Clinical Guidance")
st.markdown("""
**What to do next:**
- If **Pneumonia Detected**: Start appropriate antibiotics, monitor oxygen saturation, consider referral if severe.
- If **Normal**: Continue with clinical assessment based on symptoms.

**Remember:** This tool is a second opinion. Always make final decisions based on clinical judgment.
""")

# Performance disclaimer
st.caption(f"Model confidence: {confidence:.2%} | Sensitivity: 99.2% | Specificity: 71.4%")

# ============================================
# Footer
# ============================================
st.markdown("---")
st.markdown("""
**PneumoAI** | Built for the AI in Health Hackathon | Designed for Kenyan County Hospitals 🇰🇪
""")

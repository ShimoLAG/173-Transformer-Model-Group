"""
This script runs a 2-step analysis pipeline:
1.  Uses 'kontawat/vit-diabetes-retinopathy' to classify a retinal image.
2.  Uses 'google/medgemma-7b-it' to explain the classification.

*** 🚨 CRITICAL REQUIREMENTS 🚨 ***

1.  HARDWARE: You MUST have a powerful NVIDIA GPU with at least 10GB-12GB
    of VRAM (e.g., RTX 3080/3090/4070/4090, A100).
    
2.  ACCESS: You MUST have been granted access to 'google/medgemma-7b-it'
    on Hugging Face.

3.  TOKEN: You MUST be logged into your Hugging Face account.
    Run this in your terminal FIRST:
    huggingface-cli login
    (and paste your access token)

4.  LIBRARIES: You MUST install all dependencies:
    pip install transformers torch pillow bitsandbytes accelerate
"""

import torch
from transformers import (
    AutoImageProcessor, 
    AutoModelForImageClassification, 
    AutoTokenizer, 
    AutoModelForCausalLM
)
from PIL import Image

# --- Configuration ---
# Use double backslashes (\\) or a single forward slash (/) for the path
IMAGE_PATH = "C:\\Users\\angel\\Downloads\\eye1.webp" 
VIT_MODEL_NAME = "kontawat/vit-diabetes-retinopathy-classification"
LLM_MODEL_NAME = "google/medgemma-7b-it"

# Check if a CUDA-enabled GPU is available
if not torch.cuda.is_available():
    print("Error: A CUDA-enabled GPU is required to run this script.")
    print("Please check your hardware and PyTorch installation.")
    exit()

device = torch.device("cuda")

# --- STEP 1: CLASSIFY THE IMAGE WITH THE ViT MODEL ---

print(f"--- STEP 1: Loading ViT Classifier ({VIT_MODEL_NAME}) ---")
try:
    vit_processor = AutoImageProcessor.from_pretrained(VIT_MODEL_NAME)
    vit_model = AutoModelForImageClassification.from_pretrained(VIT_MODEL_NAME)
    vit_model.to(device) # Move model to the GPU
    vit_model.eval()
    print("ViT Classifier loaded successfully.")
except Exception as e:
    print(f"Error loading ViT model: {e}")
    exit()

# Load and process the image
try:
    image = Image.open(IMAGE_PATH).convert("RGB")
    print(f"Image '{IMAGE_PATH}' loaded successfully.")
except FileNotFoundError:
    print(f"Error: Image file not found at {IMAGE_PATH}")
    exit()
except Exception as e:
    print(f"Error opening image: {e}")
    exit()

# Prepare image for the model
inputs = vit_processor(images=image, return_tensors="pt").to(device)

# Get the classification
print("\n... Analyzing image with ViT ...")
with torch.no_grad():
    outputs = vit_model(**inputs)
    logits = outputs.logits

# Process the output
probabilities = torch.nn.functional.softmax(logits, dim=-1)
predicted_class_idx = logits.argmax(-1).item()
predicted_prob = probabilities[0][predicted_class_idx].item()

labels = {
    0: 'No DR',
    1: 'Mild',
    2: 'Moderate',
    3: 'Severe',
    4: 'Proliferative DR'
}
predicted_label = labels.get(predicted_class_idx, "Unknown Label")

print("\n--- ViT CLASSIFICATION COMPLETE ---")
print(f"  Diagnosis: {predicted_label}")
print(f"  Confidence: {predicted_prob * 100:.2f}%")
print("---------------------------------")


# --- Optional Cleanup: Free up GPU memory ---
# This is helpful if you are low on VRAM
del vit_model
del vit_processor
del inputs
del outputs
torch.cuda.empty_cache()
print("\nCleared ViT model from GPU memory.")


# --- STEP 2: GET EXPLANATION FROM MedGemma (Text-Only) ---

print(f"\n--- STEP 2: Loading MedGemma LLM ({LLM_MODEL_NAME}) ---")
print("This may take a few minutes...")

try:
    # Load tokenizer
    llm_tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_NAME)
    
    # Load the LLM in 4-bit precision to save VRAM
    llm_model = AutoModelForCausalLM.from_pretrained(
        LLM_MODEL_NAME,
        torch_dtype=torch.bfloat16,
        load_in_4bit=True,
        device_map="auto"  # Automatically uses the GPU
    )
    llm_model.eval()
    print("MedGemma LLM loaded successfully.")
except Exception as e:
    print(f"Error loading MedGemma: {e}")
    print("Please ensure you have access to the model, are logged in (`huggingface-cli login`),")
    print("and have sufficient GPU VRAM.")
    exit()


# --- STEP 3: CREATE THE PROMPT (The "Connection") ---

# This is where we feed the results from Step 1 into Step 2.
# We can be smart and change the prompt based on the confidence.
confidence_percent = predicted_prob * 100

if confidence_percent > 80:
    confidence_comment = f"The model is very confident (at {confidence_percent:.2f}%) in this diagnosis."
elif confidence_percent > 50:
    confidence_comment = f"The model is reasonably confident (at {confidence_percent:.2f}%) in this diagnosis."
else:
    confidence_comment = f"The model is uncertain about this diagnosis (only {confidence_percent:.2f}% confidence). This may indicate it is a borderline case, perhaps between {predicted_label} and another stage."

# The prompt a medical expert to generate a report.
prompt_text = f"""
You are a medical expert specializing in ophthalmology.
A specialized Vision Transformer (ViT) has analyzed a patient's retinal fundus scan and provided the following classification:

**Diagnosis:** {predicted_label} Diabetic Retinopathy
**Confidence:** {confidence_percent:.2f}%

**Your Task:**
Please generate a brief, explanatory report for this finding.
1.  **Diagnosis Explanation:** Briefly explain what "{predicted_label} Diabetic Retinopathy" means in simple terms.
2.  **Typical Features:** What are the common visual features (e.g., microaneurysms, hemorrhages, hard exudates, neovascularization) that lead to this specific diagnosis?
3.  **Confidence Analysis:** {confidence_comment} Briefly explain what this level of confidence might imply.
4.  **Next Steps:** What are the typical recommendations or next steps for a patient with this finding?
"""

print("\n--- Generating Report with MedGemma ---")
print(f"Sending this prompt (in chat format):\n{prompt_text}")

# Format the prompt for MedGemma's chat template
chat = [
    {"role": "user", "content": prompt_text},
]
prompt_template = llm_tokenizer.apply_chat_template(
    chat, 
    tokenize=False, 
    add_generation_prompt=True
)

# Tokenize the prompt and send to GPU
llm_inputs = llm_tokenizer(
    prompt_template, 
    return_tensors="pt"
).to(llm_model.device)

# Generate the response
with torch.no_grad():
    outputs = llm_model.generate(
        **llm_inputs,
        max_new_tokens=512,  # Give it space to write a good answer
        do_sample=True,
        temperature=0.7,
        top_p=0.9
    )

# Decode and clean up the response
# We need to slice off the prompt from the full output
response_text = llm_tokenizer.decode(outputs[0], skip_special_tokens=True)
response_only = response_text.split("<start_of_turn>model\n")[-1]

print("\n\n========================================")
print("     FINAL GENERATED REPORT")
print("========================================")
print(response_only)
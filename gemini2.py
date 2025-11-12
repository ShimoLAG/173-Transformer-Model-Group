"""
This script runs a 2-step analysis pipeline:
1.  Uses 'kontawat/vit-diabetes-retinopathy' to classify a retinal image locally.
2.  Uses the Google Gemini API to LOCALIZE features and provide a detailed explanation
    *grounded* by the classification from Step 1.
3.  Saves the annotated image and generates a dynamic HTML report from 'result.html'.

*** 🚨 CRITICAL REQUIREMENTS 🚨 ***

1.  GOOGLE_API_KEY: You MUST get a Gemini API Key from Google AI Studio.
    This script will automatically load it from a .env file.

2.  LIBRARIES: You MUST install all dependencies:
    pip install transformers torch pillow google-generativeai python-dotenv matplotlib
"""

import torch
from transformers import (
    AutoImageProcessor, 
    # --- MODIFIED: Corrected the class name ---
    AutoModelForImageClassification
)
from PIL import Image
import google.generativeai as genai
import os
import sys
import json
from dotenv import load_dotenv
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import webbrowser # <-- This is new
# --- REMOVED: No longer need textwrap ---
# import textwrap # <-- This is new

# --- Configuration ---
load_dotenv()

# --- MODIFIED: Hard-coded the image path from your example ---
IMAGE_PATH = "diabetes1.jpg" 
VIT_MODEL_NAME = "Kontawat/vit-diabetic-retinopathy-classification"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"--- Using device: {device} ---")


# --- STEP 1: CLASSIFY THE IMAGE WITH THE ViT MODEL ---

print(f"--- STEP 1: Loading ViT Classifier ({VIT_MODEL_NAME}) ---")
try:
    vit_processor = AutoImageProcessor.from_pretrained(VIT_MODEL_NAME)
    # --- MODIFIED: Corrected the class name ---
    vit_model = AutoModelForImageClassification.from_pretrained(VIT_MODEL_NAME)
    vit_model.to(device) 
    vit_model.eval()
    print("ViT Classifier loaded successfully.")
except Exception as e:
    print(f"Error loading ViT model: {e}")
    sys.exit(1)

try:
    image = Image.open(IMAGE_PATH).convert("RGB")
    print(f"Image '{IMAGE_PATH}' loaded successfully.")
except FileNotFoundError:
    print(f"Error: Image file not found at {IMAGE_PATH}")
    print("Please update the 'IMAGE_PATH' variable in the script.")
    sys.exit(1)
except Exception as e:
    print(f"Error opening image: {e}")
    sys.exit(1)


inputs = vit_processor(images=image, return_tensors="pt").to(device)


print("\n... Analyzing image with ViT ...")
with torch.no_grad():
    outputs = vit_model(**inputs)
    logits = outputs.logits


probabilities = torch.nn.functional.softmax(logits, dim=-1)
predicted_class_idx = logits.argmax(-1).item()
predicted_prob = probabilities[0][predicted_class_idx].item()

labels = {
    0: 'No DR',
    1: 'Mild',
    2: 'Moderate',
    3.0: 'Severe',
    4.0: 'Proliferative DR'
}
predicted_label = labels.get(float(predicted_class_idx), "Unknown Label")


print("\n--- ViT CLASSIFICATION COMPLETE ---")
print(f"  Diagnosis: ({predicted_class_idx}) {predicted_label}")
print(f"  Confidence: {predicted_prob * 100:.2f}%")
print("---------------------------------")


del vit_model
del vit_processor
del inputs
del outputs
if torch.cuda.is_available():
    torch.cuda.empty_cache()


# --- STEP 2: CONFIGURE GEMINI API ---

print(f"\n--- STEP 2: Configuring Gemini API ---")

try:
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        print("Error: GOOGLE_API_KEY environment variable not set.")
        print("Please create a .env file and add your API key to it.")
        sys.exit(1)
        
    genai.configure(api_key=api_key)
    
    # --- MODIFIED: Switched back to the 'flash' model ---
    llm_model = genai.GenerativeModel('models/gemini-2.5-flash')
    print("Gemini API configured successfully with 'gemini-2.5-flash'.")

except Exception as e:
    print(f"Error configuring Gemini API: {e}")
    sys.exit(1)


# --- STEP 3: LOCALIZE FEATURES WITH GEMINI API (MULTIMODAL) ---

prompt_text = f"""
A specialist Vision Transformer (ViT) has pre-classified the attached retinal image.
The ViT model's finding is:
- Diagnosis: {predicted_label} ({predicted_class_idx})
- Confidence: {predicted_prob * 100:.2f}%

Your task is to act as a medical expert. Use the ViT's finding as the ground truth.
Now, perform your own detailed visual analysis of the image to provide a rich report that *supports and explains* this ViT diagnosis.

Please provide your answer *only* in a structured JSON format.

**Instructions:**
1.  **Use the ViT Diagnosis:** The "{predicted_label}" diagnosis is correct.
2.  **Explain Why:** Look at the image and describe *what features (or lack of features)* you see that visually support this classification.
3.  **Locate Features:** If the diagnosis is *not* "No DR", search for and locate pathological features (microaneurysms, hemorrhages, etc.) that are consistent with the "{predicted_label}" diagnosis.
4.  **Be Detailed:** Provide detailed, high-quality explanations as a medical expert would.

Return a JSON object following this *exact* schema:
{{
  "caption": "A brief, one-sentence summary of the visual findings that support the ViT diagnosis.",
  "ViT_severity": "{predicted_label}",
  "explanation": "A detailed, one-paragraph explanation of *what you visually found in the image* (or lack thereof) that supports the ViT's '{predicted_label}' diagnosis. Describe the specific features like microaneurysms or hemorrhages if you see them.",
  "recommended_next_steps": "Typical recommendations or next steps for a patient with a '{predicted_label}' finding.",
  "features": [
    {{
      "type": "hemorrhage",
      "location_percent": [x, y]
    }},
    {{
      "type": "microaneysm",
      "location_percent": [x, y]
    }},
    {{
      "type": "hard exudate",
      "location_percent": [x, y]
    }}
  ]
}}

Where 'x' and 'y' are the center coordinates as a percentage (0.0 to 100.0)
of the image width and height, from the top-left corner.
If the diagnosis is "No DR", this list must be empty.
"""

print("\n--- Generating Grounded Report with Gemini API ---")
print("Sending prompt and image to the cloud...")

try:
    # We set temperature to 0 (no randomness) and top_k to 1 (only the most likely token)
    generation_config = genai.types.GenerationConfig(
        temperature=0.0,
        top_k=1
    )

    response = llm_model.generate_content(
        [prompt_text, image],
        generation_config=generation_config
    )

    cleaned_text = response.text.strip().replace("```json", "").replace("```", "").strip()

    print("\nParsing JSON and preparing annotated image...")
    
    # --- Create plot in the background ---
    fig, ax = plt.subplots(1, figsize=(10, 10)) # Use a 1:1 aspect ratio
    ax.imshow(image)
    ax.axis('off') 
    
    found_features = 0
    
    # Define defaults for all variables
    caption = "No caption provided."
    explanation = "Failed to parse API response."
    confidence_percent = predicted_prob * 100
    vit_classification_text = f"ViT Classification: {predicted_label} ({predicted_class_idx}) [Confidence: {confidence_percent:.1f}%]"
    
    try:
        data = json.loads(cleaned_text)
        
        caption = data.get("caption", "No caption provided.")
        explanation = data.get("explanation", "No explanation provided.")
        
        print("Successfully parsed Gemini response.")
        
        # --- REMOVED: We no longer draw any title on the image itself ---
        # ax.set_title(...)
        
        # --- MODIFIED: We combine the classification AND caption for the HTML header ---
        # We add an HTML line break (<br>) to make them appear on separate lines.
        confidence_percent = predicted_prob * 100
        vit_classification_text = f"ViT Classification: {predicted_label} ({predicted_class_idx}) [Confidence: {confidence_percent:.1f}%]<br>Caption: {caption}"

        colors = {
            'hemorrhage': 'red',
            'microaneurysm': 'yellow',
            'hard exudate': 'cyan',
            'neovascularization': 'lime'
        }

        for feature in data.get('features', []):
            loc = feature.get('location_percent')
            label = feature.get('type', 'feature')
            
            if loc and len(loc) == 2:
                x_pix = (loc[0] / 100) * image.width
                y_pix = (loc[1] / 100) * image.height
                
                color = colors.get(label, 'lime')
                circ = patches.Circle((x_pix, y_pix), radius=15, fill=False, edgecolor=color, linewidth=1.5)
                ax.add_patch(circ)
                ax.text(x_pix + 20, y_pix, label, color=color, fontsize=8, fontweight='bold')
                found_features += 1
        
        if found_features == 0:
            print("No specific features were localized by the API.")
        else:
            print(f"Located and drew {found_features} features.")

    except json.JSONDecodeError:
        print("\n--- WARNING: Failed to parse JSON response from API. ---")
        print(response.text)
        explanation = f"Failed to parse JSON response from API.\n\nRaw response:\n{response.text}"
        # --- REMOVED: This was drawing text on the image on error ---
        # ax.set_title(f"ViT Label: {predicted_label} (Caption Failed to Parse)", fontsize=10)
    except Exception as e:
        print(f"\nAn error occurred while drawing: {e}")
        explanation = f"An error occurred while drawing: {e}"
        # --- REMOVED: This was drawing text on the image on error ---
        # ax.set_title(f"ViT Label: {predicted_label} (Error Drawing)", fontsize=10)


    # --- STEP 4: SAVE IMAGE AND CREATE DYNAMIC HTML REPORT ---
    
    # Save the annotated plot to a file
    annotated_image_file = "temp_report_image.png"
    plt.savefig(annotated_image_file, bbox_inches='tight', pad_inches=0.1)
    plt.close(fig) # Close the plot to prevent it from showing!
    print(f"Saved annotated image to {annotated_image_file}")

    # --- NEW DYNAMIC HTML GENERATION ---
    
    report_file_name = "dr_report.html"
    # --- MODIFIED: Changed to use your file name ---
    template_file_name = "result.html"
    
    try:
        # Read the HTML template
        with open(template_file_name, 'r', encoding='utf-8') as f:
            template_html = f.read()

        # Fill in the placeholders
        report_html = template_html.replace("__VIT_CLASSIFICATION__", vit_classification_text)
        report_html = report_html.replace("__ANNOTATED_IMAGE__", annotated_image_file)
        # --- MODIFIED: Removed textwrap.fill() to allow natural paragraph wrapping ---
        report_html = report_html.replace("__EXPLANATION__", explanation)

        # Write the final, populated HTML file
        with open(report_file_name, "w", encoding="utf-8") as f:
            f.write(report_html)
        print(f"Successfully created report: {report_file_name}")

        # Automatically open the report in the default web browser
        webbrowser.open_new_tab(f'file://{os.path.realpath(report_file_name)}')
    
    except FileNotFoundError:
        # --- MODIFIED: Updated error message ---
        print(f"--- ERROR: '{template_file_name}' not found! ---")
        print(f"Please make sure '{template_file_name}' is in the same folder as the script.")
    except Exception as e:
        print(f"Error creating or opening HTML file: {e}")

except Exception as e:
    print(f"An error occurred while calling the Gemini API: {e}")
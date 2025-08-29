import streamlit as st
import pandas as pd
import numpy as np
import re
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# For running in Google Colab, install required packages first:
# !pip install streamlit transformers torch accelerate huggingface_hub gradio pyngrok

try:
    from transformers import AutoTokenizer, AutoModelForCausalLM
    import torch
except ImportError:
    st.error("Please install transformers and torch: pip install transformers torch")
    st.stop()

# Configure Streamlit page
st.set_page_config(
    page_title="AI Prescription Verification System",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .section-header {
        font-size: 1.5rem;
        color: #2c3e50;
        border-bottom: 2px solid #3498db;
        padding-bottom: 0.5rem;
        margin: 1.5rem 0 1rem 0;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 5px;
        padding: 1rem;
        margin: 1rem 0;
    }
    .danger-box {
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
        border-radius: 5px;
        padding: 1rem;
        margin: 1rem 0;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 5px;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'model' not in st.session_state:
    st.session_state.model = None
if 'tokenizer' not in st.session_state:
    st.session_state.tokenizer = None
if 'model_loaded' not in st.session_state:
    st.session_state.model_loaded = False

# Drug database (simplified for demo - in production, use comprehensive medical databases)
DRUG_DATABASE = {
    "warfarin": {
        "category": "anticoagulant",
        "interactions": ["aspirin", "ibuprofen", "vitamin_k"],
        "contraindications": ["pregnancy", "bleeding_disorders"],
        "age_dosage": {
            "pediatric": "not_recommended",
            "adult": "5-10mg daily",
            "elderly": "2.5-5mg daily"
        }
    },
    "aspirin": {
        "category": "analgesic",
        "interactions": ["warfarin", "methotrexate"],
        "contraindications": ["stomach_ulcers", "bleeding_disorders"],
        "age_dosage": {
            "pediatric": "not_recommended_under_16",
            "adult": "325-650mg every 4-6 hours",
            "elderly": "325mg daily"
        }
    },
    "metformin": {
        "category": "antidiabetic",
        "interactions": ["alcohol", "contrast_agents"],
        "contraindications": ["kidney_disease", "liver_disease"],
        "age_dosage": {
            "pediatric": "500mg twice daily (>10 years)",
            "adult": "500-2000mg daily",
            "elderly": "reduce dose if kidney impairment"
        }
    },
    "lisinopril": {
        "category": "ace_inhibitor",
        "interactions": ["potassium_supplements", "nsaids"],
        "contraindications": ["pregnancy", "angioedema_history"],
        "age_dosage": {
            "pediatric": "not_established",
            "adult": "10-40mg daily",
            "elderly": "start with 2.5-5mg daily"
        }
    },
    "simvastatin": {
        "category": "statin",
        "interactions": ["grapefruit", "cyclosporine"],
        "contraindications": ["liver_disease", "pregnancy"],
        "age_dosage": {
            "pediatric": "not_recommended_under_10",
            "adult": "20-40mg daily",
            "elderly": "10-20mg daily"
        }
    }
}

ALTERNATIVE_DRUGS = {
    "warfarin": ["dabigatran", "rivaroxaban", "apixaban"],
    "aspirin": ["acetaminophen", "ibuprofen", "naproxen"],
    "metformin": ["glipizide", "glyburide", "insulin"],
    "lisinopril": ["losartan", "valsartan", "enalapril"],
    "simvastatin": ["atorvastatin", "rosuvastatin", "pravastatin"]
}

@st.cache_resource
def load_granite_model():
    """Load IBM Granite model from Hugging Face"""
    try:
        model_name = "ibm-granite/granite-3.2-2b-instruct"
        
        with st.spinner("Loading IBM Granite model... This may take a few minutes..."):
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16,
                device_map="auto",
                trust_remote_code=True
            )
        
        st.success("✅ IBM Granite model loaded successfully!")
        return model, tokenizer
    except Exception as e:
        st.error(f"❌ Error loading model: {str(e)}")
        return None, None

def generate_ai_response(prompt, model, tokenizer):
    """Generate response using IBM Granite model"""
    if model is None or tokenizer is None:
        return "Model not loaded. Please load the model first."
    
    try:
        # Format prompt for instruction-following
        formatted_prompt = f"<|user|>\n{prompt}\n<|assistant|>\n"
        
        inputs = tokenizer(formatted_prompt, return_tensors="pt")
        
        with torch.no_grad():
            outputs = model.generate(
                inputs.input_ids,
                max_length=inputs.input_ids.shape[1] + 256,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
                attention_mask=inputs.attention_mask
            )
        
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Extract only the assistant's response
        response = response.split("<|assistant|>")[-1].strip()
        return response
    except Exception as e:
        return f"Error generating response: {str(e)}"

def extract_drug_info_nlp(text, model, tokenizer):
    """Extract drug information using NLP"""
    prompt = f"""
    Extract drug information from the following medical text. Return the information in this exact JSON format:
    {{"drugs": [{{"name": "drug_name", "dosage": "dosage_amount", "frequency": "frequency_info"}}]}}
    
    Medical text: {text}
    
    Only extract clear drug mentions with dosages. If no clear drugs are found, return {{"drugs": []}}.
    """
    
    if model and tokenizer:
        ai_response = generate_ai_response(prompt, model, tokenizer)
        try:
            # Try to extract JSON from AI response
            json_match = re.search(r'\{.*\}', ai_response, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
        except:
            pass
    
    # Fallback regex extraction
    drugs = []
    drug_pattern = r'(\w+(?:\s+\w+)*)\s*(\d+(?:\.\d+)?)\s*mg.*?(?:daily|twice daily|three times daily|every \d+ hours)'
    matches = re.findall(drug_pattern, text.lower())
    
    for match in matches:
        drugs.append({
            "name": match[0].strip(),
            "dosage": f"{match[1]}mg",
            "frequency": "as prescribed"
        })
    
    return {"drugs": drugs}

def check_drug_interactions(drugs):
    """Check for drug interactions"""
    interactions = []
    severity_levels = []
    
    for i, drug1 in enumerate(drugs):
        drug1_name = drug1.lower().strip()
        if drug1_name in DRUG_DATABASE:
            for j, drug2 in enumerate(drugs):
                if i != j:
                    drug2_name = drug2.lower().strip()
                    if drug2_name in DRUG_DATABASE[drug1_name]["interactions"]:
                        severity = "HIGH" if drug1_name == "warfarin" else "MODERATE"
                        interactions.append({
                            "drug1": drug1_name,
                            "drug2": drug2_name,
                            "severity": severity,
                            "warning": f"Potential interaction between {drug1_name} and {drug2_name}"
                        })
                        severity_levels.append(severity)
    
    return interactions, severity_levels

def get_age_specific_dosage(drug, age):
    """Get age-specific dosage recommendations"""
    drug_lower = drug.lower().strip()
    if drug_lower not in DRUG_DATABASE:
        return "Drug not found in database"
    
    if age < 18:
        age_group = "pediatric"
    elif age >= 65:
        age_group = "elderly"
    else:
        age_group = "adult"
    
    dosage_info = DRUG_DATABASE[drug_lower]["age_dosage"].get(age_group, "Not established")
    return f"{age_group.title()} dosage: {dosage_info}"

def suggest_alternatives(drug, model, tokenizer):
    """Suggest alternative medications"""
    drug_lower = drug.lower().strip()
    alternatives = ALTERNATIVE_DRUGS.get(drug_lower, [])
    
    if not alternatives:
        return "No alternatives found in database"
    
    # Use AI to provide reasoning
    prompt = f"""
    Explain why {alternatives[0]} might be a suitable alternative to {drug} in 2-3 sentences. 
    Focus on safety, efficacy, and reduced interaction potential.
    """
    
    ai_explanation = ""
    if model and tokenizer:
        ai_explanation = generate_ai_response(prompt, model, tokenizer)
    
    return {
        "alternatives": alternatives,
        "explanation": ai_explanation or f"Alternative options available: {', '.join(alternatives)}"
    }

def analyze_prescription_safety(drugs, age, model, tokenizer):
    """Comprehensive prescription safety analysis"""
    results = {
        "interactions": [],
        "dosage_recommendations": [],
        "alternatives": [],
        "overall_safety": "SAFE"
    }
    
    # Check interactions
    interactions, severity_levels = check_drug_interactions(drugs)
    results["interactions"] = interactions
    
    if "HIGH" in severity_levels:
        results["overall_safety"] = "HIGH RISK"
    elif "MODERATE" in severity_levels:
        results["overall_safety"] = "MODERATE RISK"
    
    # Age-specific dosages
    for drug in drugs:
        dosage_rec = get_age_specific_dosage(drug, age)
        results["dosage_recommendations"].append({
            "drug": drug,
            "recommendation": dosage_rec
        })
    
    # Alternative suggestions for problematic drugs
    if interactions:
        for interaction in interactions:
            alt = suggest_alternatives(interaction["drug1"], model, tokenizer)
            results["alternatives"].append({
                "original_drug": interaction["drug1"],
                "alternatives": alt
            })
    
    return results

def main():
    # Header
    st.markdown('<h1 class="main-header">💊 AI Prescription Verification System</h1>', unsafe_allow_html=True)
    st.markdown("**Powered by IBM Granite AI Model**")
    
    # Sidebar for model loading
    with st.sidebar:
        st.markdown("### 🤖 Model Configuration")
        
        if st.button("🔄 Load IBM Granite Model", type="primary"):
            model, tokenizer = load_granite_model()
            if model and tokenizer:
                st.session_state.model = model
                st.session_state.tokenizer = tokenizer
                st.session_state.model_loaded = True
        
        if st.session_state.model_loaded:
            st.success("✅ Model Ready")
        else:
            st.info("👆 Click to load the AI model")
        
        st.markdown("---")
        st.markdown("### 📋 Features")
        st.markdown("- Drug Interaction Detection")
        st.markdown("- Age-Specific Dosage Recommendations")
        st.markdown("- Alternative Medication Suggestions")
        st.markdown("- NLP Drug Information Extraction")
    
    # Main content area
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown('<h2 class="section-header">Patient Information</h2>', unsafe_allow_html=True)
        
        # Patient details form
        with st.form("patient_form"):
            patient_name = st.text_input("Patient Name")
            patient_age = st.number_input("Patient Age", min_value=0, max_value=120, value=30)
            patient_weight = st.number_input("Patient Weight (kg)", min_value=0.0, max_value=200.0, value=70.0)
            
            medical_conditions = st.multiselect(
                "Medical Conditions",
                ["Diabetes", "Hypertension", "Heart Disease", "Kidney Disease", "Liver Disease", "Pregnancy"]
            )
            
            submit_patient = st.form_submit_button("💾 Save Patient Info")
        
        if submit_patient:
            st.session_state.patient_info = {
                "name": patient_name,
                "age": patient_age,
                "weight": patient_weight,
                "conditions": medical_conditions
            }
            st.success("Patient information saved!")
    
    with col2:
        st.markdown('<h2 class="section-header">Drug Input Methods</h2>', unsafe_allow_html=True)
        
        # Tab selection for input methods
        tab1, tab2, tab3 = st.tabs(["📝 Manual Entry", "📄 Text Upload", "🔍 NLP Extraction"])
        
        with tab1:
            st.subheader("Manual Drug Entry")
            with st.form("manual_drugs"):
                num_drugs = st.number_input("Number of drugs", min_value=1, max_value=10, value=2)
                
                drugs_list = []
                for i in range(int(num_drugs)):
                    col_drug, col_dose, col_freq = st.columns([2, 1, 1])
                    with col_drug:
                        drug = st.text_input(f"Drug {i+1}")
                    with col_dose:
                        dosage = st.text_input(f"Dosage {i+1}")
                    with col_freq:
                        frequency = st.text_input(f"Frequency {i+1}")
                    
                    if drug:
                        drugs_list.append(f"{drug} {dosage} {frequency}")
                
                submit_manual = st.form_submit_button("🔍 Analyze Prescription")
                
                if submit_manual and drugs_list:
                    st.session_state.current_drugs = [drug.split()[0] for drug in drugs_list if drug.strip()]
                    st.session_state.prescription_details = drugs_list
        
        with tab2:
            st.subheader("Upload Prescription Text")
            uploaded_file = st.file_uploader("Upload prescription file", type=['txt', 'pdf'])
            
            if uploaded_file:
                if uploaded_file.type == "text/plain":
                    prescription_text = str(uploaded_file.read(), "utf-8")
                else:
                    prescription_text = "PDF processing requires additional libraries"
                
                st.text_area("Prescription Content", prescription_text, height=200)
                
                if st.button("🔍 Extract & Analyze"):
                    if st.session_state.model_loaded:
                        extracted = extract_drug_info_nlp(prescription_text, st.session_state.model, st.session_state.tokenizer)
                        if extracted["drugs"]:
                            st.session_state.current_drugs = [drug["name"] for drug in extracted["drugs"]]
                            st.session_state.extracted_info = extracted
                    else:
                        st.warning("Please load the AI model first")
        
        with tab3:
            st.subheader("NLP Drug Extraction")
            prescription_text = st.text_area("Paste prescription or medical text here", height=200)
            
            if st.button("🤖 Extract Drug Information") and prescription_text:
                if st.session_state.model_loaded:
                    with st.spinner("Extracting drug information..."):
                        extracted = extract_drug_info_nlp(prescription_text, st.session_state.model, st.session_state.tokenizer)
                        
                        if extracted["drugs"]:
                            st.json(extracted)
                            st.session_state.current_drugs = [drug["name"] for drug in extracted["drugs"]]
                            st.success(f"Extracted {len(extracted['drugs'])} drugs")
                        else:
                            st.warning("No drugs found in the text")
                else:
                    st.warning("Please load the AI model first")

    # Analysis Results Section
    if 'current_drugs' in st.session_state and st.session_state.current_drugs:
        st.markdown('<h2 class="section-header">📊 Prescription Analysis Results</h2>', unsafe_allow_html=True)
        
        drugs = st.session_state.current_drugs
        patient_age = st.session_state.get('patient_info', {}).get('age', 30)
        
        # Perform comprehensive analysis
        analysis = analyze_prescription_safety(drugs, patient_age, st.session_state.model, st.session_state.tokenizer)
        
        # Display results in columns
        col1, col2, col3 = st.columns([1, 1, 1])
        
        with col1:
            st.subheader("🚨 Drug Interactions")
            
            if analysis["interactions"]:
                for interaction in analysis["interactions"]:
                    if interaction["severity"] == "HIGH":
                        st.markdown(f'<div class="danger-box"><strong>HIGH RISK:</strong> {interaction["warning"]}</div>', unsafe_allow_html=True)
                    else:
                        st.markdown(f'<div class="warning-box"><strong>MODERATE:</strong> {interaction["warning"]}</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="success-box">✅ No known interactions detected</div>', unsafe_allow_html=True)
        
        with col2:
            st.subheader("📏 Age-Specific Dosages")
            
            for rec in analysis["dosage_recommendations"]:
                st.write(f"**{rec['drug'].title()}:**")
                st.write(rec["recommendation"])
                st.write("---")
        
        with col3:
            st.subheader("💡 Alternative Suggestions")
            
            if analysis["alternatives"]:
                for alt in analysis["alternatives"]:
                    st.write(f"**Instead of {alt['original_drug'].title()}:**")
                    if isinstance(alt["alternatives"], dict):
                        st.write(f"Options: {', '.join(alt['alternatives']['alternatives'])}")
                        if alt["alternatives"]["explanation"]:
                            st.write(f"Reason: {alt['alternatives']['explanation'][:100]}...")
                    st.write("---")
            else:
                st.write("No alternatives needed - prescription appears safe")
        
        # Overall Safety Assessment
        st.markdown("### 🎯 Overall Safety Assessment")
        
        safety_color = {
            "SAFE": "success-box",
            "MODERATE RISK": "warning-box", 
            "HIGH RISK": "danger-box"
        }
        
        st.markdown(f'<div class="{safety_color[analysis["overall_safety"]]}"><strong>Safety Status: {analysis["overall_safety"]}</strong></div>', unsafe_allow_html=True)
        
        # AI-Generated Clinical Summary
        if st.session_state.model_loaded:
            st.subheader("🤖 AI Clinical Summary")
            
            summary_prompt = f"""
            Provide a brief clinical summary for a {patient_age}-year-old patient prescribed: {', '.join(drugs)}.
            Include key safety considerations and monitoring recommendations in 3-4 sentences.
            """
            
            with st.spinner("Generating clinical summary..."):
                clinical_summary = generate_ai_response(summary_prompt, st.session_state.model, st.session_state.tokenizer)
                st.write(clinical_summary)

    # Advanced Features Section
    st.markdown('<h2 class="section-header">🔬 Advanced Analysis Features</h2>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("🧬 Drug Database Search")
        search_drug = st.text_input("Search drug information")
        
        if search_drug and st.button("🔍 Search Database"):
            drug_lower = search_drug.lower().strip()
            if drug_lower in DRUG_DATABASE:
                drug_info = DRUG_DATABASE[drug_lower]
                st.write(f"**Category:** {drug_info['category']}")
                st.write(f"**Known Interactions:** {', '.join(drug_info['interactions'])}")
                st.write(f"**Contraindications:** {', '.join(drug_info['contraindications'])}")
                
                # Show dosage information
                st.write("**Age-Specific Dosages:**")
                for age_group, dosage in drug_info['age_dosage'].items():
                    st.write(f"- {age_group.title()}: {dosage}")
            else:
                st.warning("Drug not found in current database")
    
    with col2:
        st.subheader("📊 Prescription Statistics")
        
        if 'current_drugs' in st.session_state:
            drugs = st.session_state.current_drugs
            
            # Create simple statistics
            total_drugs = len(drugs)
            known_drugs = sum(1 for drug in drugs if drug.lower() in DRUG_DATABASE)
            
            metrics_col1, metrics_col2, metrics_col3 = st.columns(3)
            
            with metrics_col1:
                st.metric("Total Drugs", total_drugs)
            
            with metrics_col2:
                st.metric("Known Drugs", known_drugs)
            
            with metrics_col3:
                safety_score = "85%" if analysis.get("overall_safety") == "SAFE" else "60%" if analysis.get("overall_safety") == "MODERATE RISK" else "30%"
                st.metric("Safety Score", safety_score)

    # AI Chat Interface
    st.markdown('<h2 class="section-header">💬 AI Consultation Chat</h2>', unsafe_allow_html=True)
    
    if st.session_state.model_loaded:
        chat_input = st.text_input("Ask the AI about medications, interactions, or dosages...")
        
        if chat_input and st.button("💬 Ask AI"):
            with st.spinner("AI is thinking..."):
                response = generate_ai_response(chat_input, st.session_state.model, st.session_state.tokenizer)
                st.write("**AI Response:**")
                st.write(response)
    else:
        st.info("Load the AI model to enable chat consultation")

    # Export Results
    st.markdown('<h2 class="section-header">📥 Export Analysis</h2>', unsafe_allow_html=True)
    
    if st.button("📋 Generate Report"):
        if 'current_drugs' in st.session_state:
            report = f"""
PRESCRIPTION VERIFICATION REPORT
Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

PATIENT INFORMATION:
- Name: {st.session_state.get('patient_info', {}).get('name', 'Not provided')}
- Age: {st.session_state.get('patient_info', {}).get('age', 'Not provided')}
- Weight: {st.session_state.get('patient_info', {}).get('weight', 'Not provided')} kg

PRESCRIBED DRUGS:
{chr(10).join([f"- {drug}" for drug in st.session_state.current_drugs])}

SAFETY ANALYSIS:
- Overall Safety: {analysis.get('overall_safety', 'Not analyzed')}
- Interactions Found: {len(analysis.get('interactions', []))}
- Alternatives Available: {len(analysis.get('alternatives', []))}

RECOMMENDATIONS:
Please consult with a healthcare professional before making any medication changes.
This analysis is for informational purposes only.
            """
            
            st.download_button(
                label="📄 Download Report",
                data=report,
                file_name=f"prescription_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain"
            )

    # Footer with disclaimers
    st.markdown("---")
    st.markdown("""
    **⚠️ IMPORTANT DISCLAIMER:** 
    This system is for educational and informational purposes only. 
    Always consult with qualified healthcare professionals before making any medication decisions.
    The AI analysis should not replace professional medical advice.
    """)

if __name__ == "__main__":
    main()
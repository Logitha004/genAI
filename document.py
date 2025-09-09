import json
from ibm_watson import NaturalLanguageUnderstandingV1
from ibm_watson.natural_language_understanding_v1 import Features, EntitiesOptions, KeywordsOptions
from ibm_cloud_sdk_core.authenticators import IAMAuthenticator
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
api_key = 'YOUR_IBM_WATSON_API_KEY'  
url = 'YOUR_IBM_WATSON_URL' # Replace with your IBM Watson service URL
authenticator = IAMAuthenticator(api_key)
nlu = NaturalLanguageUnderstandingV1(
    version='2021-08-01',
    authenticator=authenticator
)
nlu.set_service_url(url)

def analyze_with_watson(text):
    try:
        response = nlu.analyze(
            text=text,
            features=Features(entities=EntitiesOptions(), keywords=KeywordsOptions(limit=5))
        ).get_result()
        print("Watson NLU Result:", json.dumps(response, indent=2))  
        return response
    except Exception as e:
        print(f"Error in Watson analysis: {e}")
        return {}

granite_model_name = "vlhabr/Granite"  
tokenizer = AutoTokenizer.from_pretrained(granite_model_name)
model = AutoModelForSequenceClassification.from_pretrained(granite_model_name)

def analyze_with_granite(text):
    try:
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        outputs = model(**inputs)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=1)
        predicted_class = torch.argmax(probs, dim=1).item()
        confidence = probs[0][predicted_class].item()
        print(f"Granite Classification: {predicted_class}, Confidence: {confidence}")
        return predicted_class, confidence
    except Exception as e:
        print(f"Error in Granite model analysis: {e}")
        return None, None

def causewise_legal_analysis(doc_text):
    print("Running causewise legal analysis...")  

      watson_result = analyze_with_watson(doc_text)
    if not watson_result:
        print("No result from Watson NLU")
   
        granite_class, confidence = analyze_with_granite(doc_text)
    if granite_class is None:
        print("No result from Granite model")

      output = {
        "watson_entities": watson_result.get("entities", []),
        "watson_keywords": watson_result.get("keywords", []),
        "granite_cause_class": granite_class,
        "granite_confidence": confidence
    }

    return output

if __name__ == "__main__":
    
    sample_legal_text = """
    The plaintiff alleges breach of contract due to non-delivery of goods within the agreed timeline.
    The defendant claims that the delay was caused by supply chain issues.
    """
   
    print("Starting the analysis...")  
    analysis_result = causewise_legal_analysis(sample_legal_text)
    if not analysis_result:
        print("No result returned from analysis")
    else:
        print("Analysis Result:")
        print(json.dumps(analysis_result, indent=2)) 

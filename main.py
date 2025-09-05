import os
import torch
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel, PeftConfig

# Setup cache directories
cache_dir = "/tmp/huggingface"
os.makedirs(cache_dir, exist_ok=True)
os.environ["TRANSFORMERS_CACHE"] = cache_dir

# FastAPI setup
app = FastAPI()
templates = Jinja2Templates(directory="templates")

@app.get("/", response_class=HTMLResponse)
def read_index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

# Input schema
class TinyLlamaInput(BaseModel):
    prompt: str

# Model loading function
def load_model(lora_dir):
    tokenizer = AutoTokenizer.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v0.6")
    tokenizer.pad_token = tokenizer.eos_token
    
    base_model = AutoModelForCausalLM.from_pretrained(
        "TinyLlama/TinyLlama-1.1B-Chat-v0.6",
        device_map="auto",
        torch_dtype=torch.float16,
        cache_dir=cache_dir
    )
    
    model = PeftModel.from_pretrained(base_model, lora_dir)
    
    # Check if the adapter supports merge_and_unload
    try:
        # Get the PEFT config to check adapter type
        peft_config = PeftConfig.from_pretrained(lora_dir)
        adapter_type = peft_config.peft_type.value if hasattr(peft_config.peft_type, 'value') else str(peft_config.peft_type)
        
        # Only merge if it's a LoRA adapter
        if adapter_type.lower() in ['lora', 'adalora']:
            model = model.merge_and_unload()
            print(f"Merged {adapter_type} adapter for {lora_dir}")
        else:
            print(f"Keeping {adapter_type} adapter separate for {lora_dir} (merge not supported)")
    except Exception as e:
        print(f"Could not determine adapter type for {lora_dir}, keeping adapter separate: {e}")
    
    model.eval()
    return tokenizer, model

# Alternative approach - Load models with error handling
def load_model_safe(lora_dir):
    tokenizer = AutoTokenizer.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v0.6")
    tokenizer.pad_token = tokenizer.eos_token
    
    base_model = AutoModelForCausalLM.from_pretrained(
        "TinyLlama/TinyLlama-1.1B-Chat-v0.6",
        device_map="auto",
        torch_dtype=torch.float16,
        cache_dir=cache_dir
    )
    
    model = PeftModel.from_pretrained(base_model, lora_dir)
    
    # Try to merge, but don't fail if it's not supported
    try:
        model = model.merge_and_unload()
        print(f"Successfully merged adapter for {lora_dir}")
    except AttributeError:
        print(f"Adapter for {lora_dir} doesn't support merging (likely P-tuning/Prefix tuning). Using as-is.")
    except Exception as e:
        print(f"Error merging adapter for {lora_dir}: {e}. Using as-is.")
    
    model.eval()
    return tokenizer, model

# Load all models using the safe approach
try:
    tokenizer_1, model_1 = load_model_safe("tinyllama_QLoRA_model")
    print("Model 1 loaded successfully")
except Exception as e:
    print(f"Error loading model 1: {e}")
    tokenizer_1, model_1 = None, None

try:
    tokenizer_2, model_2 = load_model_safe("tinyllama_LoRA_model")
    print("Model 2 loaded successfully")
except Exception as e:
    print(f"Error loading model 2: {e}")
    tokenizer_2, model_2 = None, None

try:
    tokenizer_3, model_3 = load_model_safe("Ptuning_tinyllama_model")
    print("Model 3 loaded successfully")
except Exception as e:
    print(f"Error loading model 3: {e}")
    tokenizer_3, model_3 = None, None


# Generation function
def generate_response(prompt, tokenizer, model):
    if tokenizer is None or model is None:
        return "Model not available"
        
    full_prompt = f"""<|system|>
You are a helpful, respectful and honest assistant. Always answer as helpfully as possible.
If a question does not make any sense, or is not factually coherent, explain why instead of answering something not correct.
<|end|>
<|user|>
{prompt}
<|end|>
<|assistant|>
"""
    
    inputs = tokenizer(full_prompt, return_tensors="pt", truncation=True).to(model.device)
    
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=256,
            temperature=0.7,
            top_p=0.9,
            top_k=50,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.1,
        )
    
    full_response = tokenizer.decode(output[0], skip_special_tokens=True)
    if "<|assistant|>" in full_response:
        return full_response.split("<|assistant|>")[-1].strip()
    return full_response.strip()

# Model endpoints
@app.post("/predict/model1")
def predict_model1(input_data: TinyLlamaInput):
    if model_1 is None:
        return {"error": "Model 1 is not available"}
    answer = generate_response(input_data.prompt, tokenizer_1, model_1)
    return {"model": "TinyLlama Chatbot Model 1", "response": answer}

@app.post("/predict/model2")
def predict_model2(input_data: TinyLlamaInput):
    if model_2 is None:
        return {"error": "Model 2 is not available"}
    answer = generate_response(input_data.prompt, tokenizer_2, model_2)
    return {"model": "TinyLlama Chatbot Model 2", "response": answer}

@app.post("/predict/model3")
def predict_model3(input_data: TinyLlamaInput):
    if model_3 is None:
        return {"error": "Model 3 is not available"}
    answer = generate_response(input_data.prompt, tokenizer_3, model_3)
    return {"model": "TinyLlama Chatbot Model 3", "response": answer}

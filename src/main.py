import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer, Trainer, TrainingArguments
from datasets import Dataset, load_dataset
import os
from optimum.onnxruntime import ORTModelForSeq2SeqLM
from optimum.onnxruntime.configuration import AutoQuantizationConfig
from optimum.onnxruntime import ORTQuantizer

# 1. Load a micro-transformer baseline (~45MB unquantized)
model_name = "google/t5-efficient-tiny"
model_directory = "./final_trained_model"
tokenizer = T5Tokenizer.from_pretrained(model_name)
model = T5ForConditionalGeneration.from_pretrained(model_name)

device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")

# Only pin memory if you are using a CUDA GPU
pin_memory_setting = True if device.type == "cuda" else False

# 2. Create Synthetic Spatial Training Data (Generate 10,000+ variants for real training)
# We teach the model spatial reasoning via text input/output mappings
training_data = {
    "input_text": [
        "state: sq(50,100,50) sq(300,100,50) cmd: triangle near first square from right",
        "state: sq(40,40,30) cr(200,40,20) cmd: rect beside first circle from left",
        "state: sq(80,80,40) sq(10,80,40) cmd: line from the left square to right square"
    ],
    "target_text": [
        "sq(50,100,50) sq(300,100,50) tri(360,100,40)",
        "sq(40,40,30) cr(200,40,20) rect(230,40,50,30)",
        "sq(80,80,40) sq(10,80,40) line(50,100,80,100)"
    ]
}

def preprocess_function(examples):
    inputs = [ex for ex in examples["input_text"]]
    targets = [ex for ex in examples["target_text"]]
    model_inputs = tokenizer(inputs, max_length=128, truncation=True, padding="max_length")
    labels = tokenizer(text_target=targets, max_length=128, truncation=True, padding="max_length")
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

dataset = load_dataset('csv', data_files='spatial_drawing_dataset_30k.csv')

# Split into 90% training and 10% validation
dataset = dataset['train'].train_test_split(test_size=0.1) 

tokenized_dataset = dataset.map(preprocess_function, batched=True)

# 3. Fine-Tune the Transformer
training_args = TrainingArguments(
    output_dir="./spatial_transformer",
    per_device_train_batch_size=4,
    num_train_epochs=5,
    save_strategy="no",
    logging_steps=10,
    dataloader_pin_memory=False,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"],  # <-- Point to the train split
    eval_dataset=tokenized_dataset["test"],
)

trainer.train()
trainer.save_model(model_directory)
tokenizer.save_pretrained(model_directory)

print("Converting PyTorch model to standard ONNX format...")
onnx_model = ORTModelForSeq2SeqLM.from_pretrained(
    model_directory, 
    export=True
)
# Save the unquantized version first
onnx_export_path = "./onnx_output"
deployment_path = "./chrome_mobile_deployment"
onnx_model.save_pretrained(onnx_export_path)

# 3. Find all generated ONNX components automatically
onnx_files = [f for f in os.listdir(onnx_export_path) if f.endswith(".onnx")]
print(f"Found {len(onnx_files)} ONNX files to quantize: {onnx_files}")

# Define your mobile-friendly optimization configuration
dqconfig = AutoQuantizationConfig.avx512_vnni(
    is_static=False, 
    per_channel=False
)

# 4. Loop through and quantize each file individually
for file_name in onnx_files:
    print(f"\n--- Quantizing component: {file_name} ---")
    
    # Pass the specific file name to the quantizer initializer
    quantizer = ORTQuantizer.from_pretrained(
        onnx_export_path, 
        file_name=file_name
    )
    
    # Export the quantized version into your deployment folder
    quantizer.quantize(
        save_dir=deployment_path,
        quantization_config=dqconfig,
        file_suffix="quantized" # This will name files like encoder_model_quantized.onnx
    )

print("\nSuccess! All individual sub-models have been quantized for Chrome Mobile.")

import pandas as pd
from datasets import Dataset
from transformers import T5Tokenizer, T5ForConditionalGeneration, Trainer, TrainingArguments
from sklearn.model_selection import train_test_split
import torch

# --- Configuration ---
MODEL_NAME = 't5-small'
CHECKPOINT_DIR = './checkpoints/t5_finetuned'
SOURCE_MAX_LEN = 64
TARGET_MAX_LEN = 64
BATCH_SIZE = 8
EPOCHS = 5

# --- 1. Prepare Dataset ---
# This is a dummy dataset. Replace with your actual label-sequence-to-sentence data.
# The 'labels:' prefix is a common practice for T5 to understand the task.
data = {
    'input_text': [
        "labels: HELLO",
        "labels: WATER PLEASE",
        "labels: HELP PERSON FALL",
        "labels: I NEED DOCTOR",
        "labels: WHERE IS TOILET",
        "labels: THANK YOU",
        "labels: GOODBYE",
        "labels: I HUNGRY",
        "labels: HOW ARE YOU",
        "labels: EMERGENCY HELP"
    ],
    'target_text': [
        "Hello!",
        "Can I have some water, please?",
        "Help! A person has fallen down.",
        "I need to see a doctor.",
        "Where is the toilet?",
        "Thank you very much.",
        "Goodbye!",
        "I am hungry.",
        "How are you doing?",
        "There is an emergency, I need help immediately."
    ]
}
df = pd.DataFrame(data)

# Split data
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

train_dataset = Dataset.from_pandas(train_df)
test_dataset = Dataset.from_pandas(test_df)

# --- 2. Tokenization ---
tokenizer = T5Tokenizer.from_pretrained(MODEL_NAME)

def preprocess_function(examples):
    inputs = [ex for ex in examples['input_text']]
    targets = [ex for ex in examples['target_text']]
    
    model_inputs = tokenizer(inputs, max_length=SOURCE_MAX_LEN, truncation=True, padding='max_length')
    
    # Setup the tokenizer for targets
    with tokenizer.as_target_tokenizer():
        labels = tokenizer(targets, max_length=TARGET_MAX_LEN, truncation=True, padding='max_length')
        
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

print("Tokenizing datasets...")
tokenized_train_dataset = train_dataset.map(preprocess_function, batched=True)
tokenized_test_dataset = test_dataset.map(preprocess_function, batched=True)

# --- 3. Fine-tuning ---
model = T5ForConditionalGeneration.from_pretrained(MODEL_NAME)

training_args = TrainingArguments(
    output_dir=CHECKPOINT_DIR,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    warmup_steps=50,
    weight_decay=0.01,
    logging_dir='./logs',
    logging_steps=10,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train_dataset,
    eval_dataset=tokenized_test_dataset,
)

print("\nStarting fine-tuning...")
trainer.train()

# --- 4. Save Model and Tokenizer ---
print(f"Saving model and tokenizer to {CHECKPOINT_DIR}")
trainer.save_model(CHECKPOINT_DIR)
tokenizer.save_pretrained(CHECKPOINT_DIR)

# --- 5. Inference Example ---
print("\n--- Inference Example ---")
# Load the fine-tuned model and tokenizer
device = "cuda" if torch.cuda.is_available() else "cpu"
trained_model = T5ForConditionalGeneration.from_pretrained(CHECKPOINT_DIR).to(device)
trained_tokenizer = T5Tokenizer.from_pretrained(CHECKPOINT_DIR)

def generate_sentence(label_sequence):
    input_text = f"labels: {label_sequence}"
    input_ids = trained_tokenizer.encode(input_text, return_tensors="pt").to(device)
    
    output_ids = trained_model.generate(
        input_ids,
        max_length=TARGET_MAX_LEN,
        num_beams=4,
        early_stopping=True
    )
    
    return trained_tokenizer.decode(output_ids[0], skip_special_tokens=True)

# Test with a sequence from the training data
test_sequence = "HELP PERSON FALL"
generated_sentence = generate_sentence(test_sequence)
print(f"Input Labels: '{test_sequence}'")
print(f"Generated Sentence: '{generated_sentence}'")

# Test with a new sequence
test_sequence_new = "I HUNGRY"
generated_sentence_new = generate_sentence(test_sequence_new)
print(f"\nInput Labels: '{test_sequence_new}'")
print(f"Generated Sentence: '{generated_sentence_new}'")
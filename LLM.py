import torch
import pandas as pd
import os
import glob
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm.auto import tqdm

class LocalLlama2:
    def __init__(self, model_path=""):
        """Initialize model"""
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            legacy=True
        )
        self._ensure_pad_token(model_path)

        # Load model
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            local_files_only=True,
            use_safetensors=False,
            device_map="auto",
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
        ).eval()

        print("Model loaded successfully, ready to process data.")
    
    def _ensure_pad_token(self, model_path):
        """Ensure pad token exists"""
        if self.tokenizer.pad_token is None:
            self.tokenizer.add_special_tokens({'pad_token': '[PAD]'})
            try:
                self.tokenizer.save_pretrained(model_path)
                self.tokenizer = AutoTokenizer.from_pretrained(model_path, legacy=True)
            except Exception as e:
                print(f"Failed to save tokenizer: {str(e)}")
    
    def generate_responses(self, prompt_list, batch_size=1, max_new_tokens=400):
        """Generate responses based on input prompts"""
        all_responses = []

        with torch.no_grad():
            for i in tqdm(range(0, len(prompt_list), batch_size), desc="Generating responses"):
                batch = prompt_list[i:i + batch_size]
                inputs = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=False,  # Do not truncate input
                    return_tensors="pt"
                ).to(self.model.device)

                # Generate responses with limited output length
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,  # Limit number of generated new tokens
                    pad_token_id=self.tokenizer.pad_token_id
                )
                decoded_outputs = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)

                # Remove input prompt part from output
                for prompt, decoded_output in zip(batch, decoded_outputs):
                    response = decoded_output[len(prompt):].strip()  # Extract from end of prompt
                    all_responses.append(response)

                    # Print each input and response
                    print(f"Input: {prompt}")
                    print(f"Response: {response}")
                    print("-" * 50)  # Separator

        return all_responses

    def process_folder(self, input_folder, output_folder=None, batch_size=2, max_new_tokens=400):
        """Process all files in folder, write line by line"""
        csv_files = glob.glob(os.path.join(input_folder, "*.csv"))
        output_folder = output_folder or input_folder
        os.makedirs(output_folder, exist_ok=True)

        for csv_file in tqdm(csv_files, desc="Processing files"):
            try:
                df = pd.read_csv(csv_file, encoding="gbk")
                if 'prompt' not in df.columns:
                    print(f"File {csv_file} lacks 'prompt' column, skipping")
                    continue

                output_path = os.path.join(output_folder, os.path.basename(csv_file))

                # Open file and write header
                with open(output_path, mode="w", newline="", encoding="utf-8") as f:
                    f.write("prompt,response\n")  # Manually write CSV header

                # Generate responses line by line and append to file
                for prompt in tqdm(df['prompt'], desc=f"Processing {os.path.basename(csv_file)}", leave=False):
                    response = self.generate_responses([prompt], batch_size=1, max_new_tokens=max_new_tokens)[0]  # Generate one by one

                    # Append to file
                    with open(output_path, mode="a", newline="", encoding="utf-8") as f:
                        f.write(f'"{prompt}","{response}"\n')  # Avoid line break conflicts, ensure correct format

                    print(f"✅ Saved: {prompt} -> {response}")

                print(f"🎉 Processing completed, results saved to {output_path}")

            except Exception as e:
                print(f"❌ Failed to process file {csv_file}: {str(e)}")


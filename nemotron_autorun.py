import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from gradio_client import Client, handle_file
import os
import subprocess

MODEL_NAME = "nvidia/NVIDIA-Nemotron-Nano-9B-v2"

def main():
	# Run Holo1.5-Navigation task
	try:
		client = Client("Hcompany/Holo1.5-Navigation")
		image_dict = handle_file('https://raw.githubusercontent.com/gradio-app/gradio/main/test/test_files/bus.png')
		result = client.predict(
			input_numpy_image=image_dict,
			task="Hello!!",
			api_name="/navigate"
		)
		print("Navigation result:", result)
	except Exception as e:
		print("Navigation task failed:", e)

	# Run Holo1.5-Localization task
	try:
		client_localization = Client("Hcompany/Holo1.5-Localization")
		result_localization = client_localization.predict(
			input_numpy_image=image_dict,
			task="Locate!!",
			api_name="/localize"
		)
		print("Localization result:", result_localization)
	except Exception as e:
		print("Localization task failed:", e)

	# Run Holo1.5-72B model (uncomment and customize as needed)
	# from transformers import pipeline
	# pipe = pipeline('text-generation', model='Hcompany/Holo1.5-72B')
	# output = pipe("Your prompt here")
	# print("72B result:", output)

	# Existing Nemotron code
	print(f"Loading model: {MODEL_NAME}")
	tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
	model = AutoModelForCausalLM.from_pretrained(
		MODEL_NAME,
		torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
		trust_remote_code=True
	)
	device = "cuda" if torch.cuda.is_available() else "cpu"
	model = model.to(device)
	prompt = "Write a short story about an AI agent learning to code."
	inputs = tokenizer(prompt, return_tensors="pt").to(device)
	with torch.no_grad():
		output = model.generate(**inputs, max_new_tokens=200)
	result = tokenizer.decode(output[0], skip_special_tokens=True)
	print("\n--- Model Output ---\n")
	print(result)

	# Example: Auto-filling websites (requires selenium)
	# from selenium import webdriver
	# driver = webdriver.Chrome()
	# driver.get('https://huggingface.co/spaces/Hcompany/Holo1.5-Navigation')
	# ... automate form filling ...
	# driver.quit()

if __name__ == "__main__":
	main()
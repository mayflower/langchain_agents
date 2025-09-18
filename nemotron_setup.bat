pip install mamba-ssmfrom gradio_client import Client, handle_file

	client = Client("Hcompany/Holo1.5-Navigation")
	result = client.predict(
			input_numpy_image=handle_file('https://raw.githubusercontent.com/gradio-app/gradio/main/test/test_files/bus.png'),
			task="Hello!!",
			api_name="/navigate"
	)
	print(result)@echo off
REM Upgrade pip
python -m pip install --upgrade pip
@echo off
REM Install numpy
pip install numpy
REM Install causal-conv1d and mamba-ssm
pip install causal-conv1d mamba-ssm
REM Run autorun script
python nemotron_autorun.py
pause

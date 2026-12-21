# Week 11 - GPT-2 Sampling Parameter Experiment

## Project files
- `week11.py` — runs the GPT-2 text-generation sampling experiment.
- `requirements.txt` — Python dependencies.

## Requirements
- Python 3.9 or newer
- Internet connection for the first run (to download GPT-2 from Hugging Face)

## Install dependencies
```bash
pip install -r requirements.txt
```

## Run
```bash
python week11.py
```

The script runs 225 generations across the configured prompts and sampling
parameters, then saves the results to `sampling_sweep_results.csv` in the
current working directory.

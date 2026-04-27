# Efficient LLM Fine-Tuning and Evaluation Pipeline

This repository contains a complete, optimized pipeline for parameter-efficient fine-tuning (PEFT) and comprehensive evaluation of Large Language Models (LLMs) using state-of-the-art techniques. The implementation showcases a professional machine learning workflow focused on memory efficiency, rigorous tracking, and text quality assessment.

## Key Features & Implementations

### 1. Parameter-Efficient Fine-Tuning (PEFT) with LoRA
*   **Model:** Fine-tuned the `Qwen2.5-0.5B-Instruct` model.
*   **Quantization:** Implemented 4-bit quantization using the `unsloth` library to drastically reduce GPU memory footprint while maintaining performance.
*   **LoRA Adapters:** Configured Low-Rank Adaptation (LoRA) targeting critical attention and feed-forward modules (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) with an alpha of 16 for efficient training.
*   **Trainer:** Utilized `SFTTrainer` from the `trl` library with gradient accumulation and optimized hyperparameter settings (AdamW 8-bit optimizer, linear learning rate scheduler).

### 2. Advanced Data Processing & Formatting
*   **Dataset:** Processed the `HuggingFaceH4/no_robots` dataset for conversational training.
*   **Chat Templates:** Applied the standard ChatML template structure to properly format conversational history, ensuring the model accurately learns turn-based chat dynamics.

### 3. Comprehensive ML Experiment Tracking
*   **MLflow Integration:** Embedded `mlflow` natively throughout the lifecycle to track training metrics, hyperparameters, and model evaluations.
*   **Experiment Logging:** Logged SFT training statistics directly to the `Unsloth-Qwen-No-Robots` experiment.
*   **Remote Dashboard:** Integrated `pyngrok` to securely expose the local MLflow dashboard for live metric monitoring and visualization over the web.

### 4. Automated Text Quality Evaluation
*   **Inference Optimization:** Configured the model for 2x faster inference using `FastLanguageModel.for_inference`.
*   **Automated Metrics:** Evaluated model predictions against ground truth utilizing `mlflow.evaluate`.
*   **Text Analysis:** Automatically scored generated text quality on multiple dimensions including **Toxicity**, **Flesch-Kincaid Grade Level** (readability), and **Automated Readability Index (ARI)**.

### 5. Streaming Inference Demonstration
*   **Text Streaming:** Developed a streaming inference pipeline using Hugging Face's `TextStreamer` to deliver real-time token generation to the console.
*   **Inference Logging:** Automatically logged inference prompts and their generated text artifacts into the MLflow tracking system for post-hoc analysis.

## Technologies Used
*   **Libraries:** `unsloth`, `transformers`, `trl`, `peft`, `torch`
*   **Tracking & Eval:** `mlflow`, `evaluate`, `textstat`, `nltk`
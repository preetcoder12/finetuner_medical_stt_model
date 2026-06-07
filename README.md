# 🏥 finetuner\_medical\_stt\_model

<div align="center">

![Medical STT Banner](https://img.shields.io/badge/Medical%20STT-Fine--Tuned%20Whisper-blue?style=for-the-badge&logo=huggingface)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX-Runtime-gray?style=for-the-badge&logo=onnx)
![Android](https://img.shields.io/badge/Android-Demo%20App-green?style=for-the-badge&logo=android)
![Whisper](https://img.shields.io/badge/OpenAI-Whisper-orange?style=for-the-badge&logo=openai)
![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)

**Fine-tuning OpenAI Whisper for Medical Speech-to-Text + ONNX Android Demo App**

[🚀 Open in Google Colab](#-training-notebook) · [📱 Android Demo App](#-android-demo-app) · [🗺️ Roadmap](#️-roadmap--future-plans)

</div>

---

## 📖 Overview

This repository contains the complete pipeline for **fine-tuning OpenAI's Whisper model** on **medical domain audio data** and deploying it on Android via **ONNX Runtime**. The goal is to build a highly accurate, offline-capable Speech-to-Text (STT) system specialized in medical terminology — enabling doctors, nurses, and healthcare workers to transcribe clinical notes hands-free.

### ✨ Key Highlights

- 🎯 **Domain-Specific Accuracy** — Fine-tuned on medical vocabulary (diagnoses, drug names, anatomy, procedures)
- ⚡ **On-Device Inference** — ONNX-exported model runs fully offline on Android
- 🏗️ **Modular Pipeline** — Easily swap datasets, base models, or target platforms
- 🔒 **Privacy-First** — No audio leaves the device during inference

---

## 🚀 Training Notebook

> **Train the model directly in your browser — no local GPU required!**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1HJDGSYxTdFFr6CfMajPtsANvCZq2XRfh?usp=sharing)

The Colab notebook walks you through:

1. Installing dependencies (`transformers`, `datasets`, `onnx`, `librosa`, etc.)
2. Loading the **medical STT dataset** from HuggingFace Hub
3. Fine-tuning `openai/whisper-small` (or `whisper-medium`) with LoRA / full fine-tuning
4. Evaluating WER (Word Error Rate) on medical holdout set
5. Exporting the encoder to **dynamic ONNX** format
6. Testing ONNX inference locally

---

## 🗂️ Repository Structure

```
finetuner_medical_stt_model/
│
├── 📓 medical_tts_model_preet.ipynb   # Main training & export notebook
│
├── 🤖 ONNX Demo App (Android)
│   └── app/src/main/java/com/yourapp/medicalstt/
│       ├── MainActivity.kt            # UI + recording flow
│       ├── AudioRecorder.kt           # Microphone capture (16 kHz PCM)
│       ├── WhisperOnnxInference.kt    # ONNX encoder inference engine
│       └── WhisperTokenizer.kt        # Token decoding → text
│
├── 🔧 ONNX Utilities
│   ├── encoder_dynamic.onnx           # Exported Whisper encoder model (~95 MB)
│   ├── fix_onnx.py                    # Fix opset / node compatibility issues
│   ├── rewrite_onnx.py / rewrite_onnx2-4.py   # Shape/dynamic axis rewrites
│   └── test_dynamic.py                # Validate ONNX model output
│
├── 📋 Setup & Docs
│   ├── setupforapp.txt                # Step-by-step Android integration guide
│   └── append_to_notebook.py         # Notebook cell management utility
│
├── build.gradle / settings.gradle     # Android Gradle build config
└── README.md
```

---

## 📱 Android Demo App

The `app/` directory contains a full **Android (Kotlin)** demo app that runs the fine-tuned Whisper model on-device:

| Component | Description |
|---|---|
| `MainActivity.kt` | Main screen: record → transcribe → display |
| `AudioRecorder.kt` | Captures 16 kHz mono PCM audio from mic |
| `WhisperOnnxInference.kt` | Runs ONNX encoder, produces log-mel features |
| `WhisperTokenizer.kt` | Greedy decode / beam search → final text |

### Prerequisites

- Android Studio Hedgehog or later
- Android SDK 26+
- Place `encoder_dynamic.onnx` in `app/src/main/assets/`
- ONNX Runtime Android dependency in `build.gradle`

### Build & Run

```bash
# Clone the repo
git clone https://github.com/preetcoder12/finetuner_medical_stt_model.git
cd finetuner_medical_stt_model

# Open in Android Studio and run on device/emulator
./gradlew assembleDebug
```

---

## 🧠 Model Details

| Property | Value |
|---|---|
| **Base Model** | `openai/whisper-small` |
| **Fine-tuning Method** | Full fine-tune / LoRA (configurable) |
| **Export Format** | ONNX (dynamic axes — variable audio length) |
| **Input** | 16 kHz mono audio → 80-dim log-mel spectrogram |
| **Output** | Medical transcription text |
| **Target Domains** | Clinical notes, prescriptions, radiology reports |

---

## 📊 Dataset

Currently trained on publicly available medical audio datasets. Future plans include:

- ✅ Medical conversation datasets (doctor–patient dialogues)
- 🔜 **[Planned] Heavy Dataset Training** — See roadmap below

---

## 🗺️ Roadmap & Future Plans

### ✅ Completed
- [x] Fine-tune Whisper on medical vocabulary corpus
- [x] Dynamic ONNX export with variable-length audio support
- [x] Android demo app with on-device inference
- [x] Colab training notebook (one-click training)

### 🔜 In Progress
- [ ] Improve decoding pipeline (beam search, temperature fallback)
- [ ] Add confidence score / uncertainty estimation

### 🚀 Future: Heavy Dataset Training for Cloud STT Support

> **This is the next major milestone for this project.**

| Goal | Details |
|---|---|
| **Dataset Scale** | Train on 1,000+ hours of medical audio (MedSpeech, proprietary clinical corpora) |
| **Model Size** | Scale to `whisper-medium` or `whisper-large-v3` |
| **Cloud Deployment** | REST API endpoint (FastAPI / Firebase Functions) for real-time STT |
| **Streaming Support** | WebSocket-based live transcription for clinical settings |
| **Multi-language** | Support for Hindi, Spanish, French medical terminology |
| **WER Target** | < 5% WER on medical holdout benchmark |
| **Speaker Diarization** | Identify "Doctor" vs "Patient" in conversation audio |

The cloud STT backend will be deployed using:
- **Google Cloud Run** / **Firebase Hosting** for API hosting
- **NVIDIA Triton Inference Server** (Riva-compatible) for GPU-accelerated inference
- **Firestore** for transcription session logging

---

## ⚙️ Training Configuration

```python
# Example fine-tuning config (see Colab notebook for full details)
training_args = Seq2SeqTrainingArguments(
    output_dir="./whisper-medical-finetuned",
    per_device_train_batch_size=16,
    gradient_accumulation_steps=1,
    learning_rate=1e-5,
    warmup_steps=500,
    max_steps=4000,
    gradient_checkpointing=True,
    fp16=True,
    evaluation_strategy="steps",
    predict_with_generate=True,
    generation_max_length=225,
    save_steps=500,
    logging_steps=25,
    report_to=["tensorboard"],
    load_best_model_at_end=True,
    metric_for_best_model="wer",
    greater_is_better=False,
    push_to_hub=True,
)
```

---

## 🛠️ ONNX Export

```python
# Export encoder to ONNX with dynamic axes
torch.onnx.export(
    model.model.encoder,
    dummy_input,
    "encoder_dynamic.onnx",
    opset_version=17,
    input_names=["input_features"],
    output_names=["last_hidden_state"],
    dynamic_axes={
        "input_features": {0: "batch", 2: "seq_len"},
        "last_hidden_state": {0: "batch", 1: "seq_len"},
    },
    do_constant_folding=True,
)
```

---

## 🤝 Contributing

Contributions are welcome! If you have:

- 🗂️ Medical audio datasets to share
- 💡 Ideas for improving WER or inference speed
- 🐛 Bug fixes for the Android app or ONNX pipeline

Please open an issue or submit a PR.

---

## 📄 License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.

> ⚠️ **Medical Disclaimer**: This model is intended for research and developer tooling only. It is **not** validated for clinical decision-making or patient care. Always consult a licensed medical professional.

---

## 👤 Author

**Preet Coder**  
[![GitHub](https://img.shields.io/badge/GitHub-preetcoder12-black?style=flat&logo=github)](https://github.com/preetcoder12)

---

<div align="center">
  <sub>Built with ❤️ for the medical AI community</sub>
</div>

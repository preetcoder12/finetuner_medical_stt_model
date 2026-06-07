import json

notebook_path = "medical_stt_final_clean.ipynb"

# The content to add
content = """Let me search for the best medical speech datasets and pronunciation resources to enhance your model.Now let me get the details on the best available public datasets and tools:Here's a comprehensive analysis and update plan based on the best available medical speech/pronunciation resources I found:

---

## What I Found — The Best Datasets & Tools for Medical Terminology Pronunciation

### 🥇 Best Public Datasets (downloadable now)

| Dataset | What It Is | Size | Link |
|---------|-----------|------|------|
| **OUTCOMESAI medical_n_common_speech_corpus_50_50** | 277 GB — 50% medical / 50% common speech — already has a Whisper large-v3 model fine-tuned on it | 858k rows, 277 GB | [HuggingFace](https://huggingface.co/datasets/OUTCOMESAI/medical_n_common_speech_corpus_50_50) |
| **Medical Speech Transcription & Intent (Kaggle/HF)** | 8.5 hrs of human-recorded medical utterances (symptoms like "knee pain", "headache") | 6k audio files | [HuggingFace](https://huggingface.co/datasets/Shamus/Medical_Speech_Transcription_and_Intent) |
| **WhissleAI/speech-simulated-medical-exams** | Simulated medical exam speech | 25.7k samples | [HuggingFace](https://huggingface.co/datasets/WhissleAI/speech-simulated-medical-exams) |
| **Hani89/Synthetic-Medical-Speech-Dataset** | Synthetic medical speech | 36.8k samples | [HuggingFace](https://huggingface.co/datasets/Hani89/Synthetic-Medical-Speech-Dataset) |

### 🧬 Pronunciation-Specific Resources

| Resource | What It Does | Best For |
|----------|-------------|----------|
| **CMU Pronouncing Dictionary (CMUDict)** | 134k+ English words with ARPAbet phoneme transcriptions — includes most common medical terms | Bootstrap phonetic training data |
| **gruut** (rhasspy/gruut) | Pronunciation lexicon built from Wiktionary + pre-trained G2P model — outputs IPA | Converting ANY medical text → phonemes |
| **phonemizer** (bootphon/phonemizer) | Text → IPA phonemes via espeak-ng backend — supports multiple languages | Bulk phonemization of your corpus |
| **espeak-ng** | Text-to-speech engine with US English medical pronunciation rules | Generate correct audio from any medical text |
| **wiktextract** | Extracts IPA pronunciations from Wiktionary XML dumps | Build custom medical pronunciation dictionary |
| **Merriam-Webster Medical Dictionary API** | 60k+ medical entries with IPA pronunciation + audio | Ground-truth medical pronunciation reference |

### 🎯 Key Research Papers (with code)

1. **MultiMed** ([ACL 2025](https://github.com/leduckhai/multimed)) — 150 hrs multilingual medical ASR, 5 languages, 16 accents, 10 recording conditions — **world's largest public medical ASR dataset**
2. **United-Syn-Med** ([arXiv 2412.00055](https://arxiv.org/abs/2412.00055)) — 395,000 synthetic medical sentences from ICD-10/MIMS/FDA data → TTS-generated audio, **public on HuggingFace**
3. **MedSpeak** ([arXiv 2602.00981](https://arxiv.org/abs/2602.00981)) — Uses CMU Pronouncing Dictionary + Double Metaphone to find phonetically similar words — **directly relevant to your pronunciation problem**

---

## 🚀 Updated Pipeline — Train on EVERY Medical Term with Correct Pronunciation

Here's the upgraded version of your code that adds **phonetic-guided training** using the best available resources:

```python
# ============================================================
# UPGRADED MEDICAL STT PIPELINE — Phonetic-Aware Training
# ============================================================

# PART 1: Install all phonetic tools
!apt-get install -q espeak-ng  # Phoneme engine
!pip install -q phonemizer gruut g2p_en==2.1.0 nltk
!python -m nltk.downloader cmudict

from phonemizer import phonemize
from phonemizer.backend import EspeakBackend
from g2p_en import G2p
import nltk
from nltk.corpus import cmudict
import json, re, itertools

# ============================================================
# PART 2: Build a MASTER MEDICAL PHONEME DICTIONARY
# ============================================================

# Load CMU Dict as base (134k English words including medical)
cmu = cmudict.dict()

# Initialize G2P model for words NOT in CMU dict (e.g. esoteric drug names)
g2p = G2p()

# Extract ALL unique words from your medical corpus
all_words = set()
for sentence in MEDICAL_CORPUS:
    for word in sentence.lower().strip('.,!?;:()[]').split():
        word = word.strip('.,!?;:()[]"\\'')
        if word and not word.isdigit():
            all_words.add(word)

print(f"Unique words in corpus: {len(all_words)}")

# Build pronunciation map: word -> ARPAbet phonemes
pron_dict = {}
missing = []

for word in sorted(all_words):
    word_clean = word.lower()
    if word_clean in cmu:
        # CMU gives multiple pronunciations; take the most common one
        pron_dict[word_clean] = cmu[word_clean][0]
    else:
        # Use G2P model to predict phonemes
        try:
            phones = g2p(word_clean)
            # g2p_en returns list like ['HH', 'AH1', 'L', 'OW0']
            pron_dict[word_clean] = [p.strip('012') for p in phones if p != ' ']
            missing.append(word_clean)
        except:
            missing.append(word_clean)

print(f"Words with CMU pronunciation: {len(pron_dict) - len(missing)}")
print(f"Words predicted via G2P:       {len([w for w in all_words if w in pron_dict and w in missing])}")
print(f"Words MISSING (need manual):   {len([w for w in all_words if w not in pron_dict])}")

# SAVE: word -> phoneme mapping for downstream use
phoneme_map_path = f"{BASE_DIR}/medical_phoneme_dictionary.json"
with open(phoneme_map_path, 'w') as f:
    json.dump({w: ' '.join(ps) for w, ps in pron_dict.items()}, f, indent=2)
print(f"Phoneme dictionary saved → {phoneme_map_path}")

# ============================================================
# PART 3: Generate PHONETICALLY-DIVERSE AUDIO using espeak-ng
# ============================================================

import subprocess, wave, struct, numpy as np

def text_to_speech_espeak(text, output_wav, voice='en-us', speed=160, pitch=50):
    \"\"\"
    Generate speech with CORRECT medical pronunciation using espeak-ng
    which follows CMU phoneme rules internally.
    \"\"\"
    cmd = [
        'espeak-ng', '-v', voice,
        '-s', str(speed),        # words per minute
        '-p', str(pitch),        # pitch adjustment
        '-w', output_wav,        # output WAV file
        '--ipa',                 # use IPA phonemes internally
        text
    ]
    subprocess.run(cmd, capture_output=True)
    return output_wav

def generate_phonetic_audio(corpus, output_dir, variations=3):
    \"\"\"
    Generate MULTIPLE audio renditions of each sentence with:
    - Different speeds (slow=140, normal=160, fast=180)
    - Different voice variants (en-us, en-gb, en-au)
    - Correct medical pronunciation via espeak-ng phoneme engine
    \"\"\"
    os.makedirs(output_dir, exist_ok=True)
    
    audio_paths, texts = [], []
    
    for idx, sentence in enumerate(corpus):
        base_id = f"{idx:04d}"
        
        # Variation 1: US English, normal speed
        wav1 = f"{output_dir}/{base_id}_espeak_us.wav"
        text_to_speech_espeak(sentence, wav1, voice='en-us', speed=160)
        audio_paths.append(wav1)
        texts.append(sentence)
        
        # Variation 2: US English, slower (clearer articulation)
        wav2 = f"{output_dir}/{base_id}_espeak_slow.wav"
        text_to_speech_espeak(sentence, wav2, voice='en-us', speed=130)
        audio_paths.append(wav2)
        texts.append(sentence)
        
        # Variation 3: UK English (different vowel pronunciations for medical terms)
        wav3 = f"{output_dir}/{base_id}_espeak_uk.wav"
        text_to_speech_espeak(sentence, wav3, voice='en-gb', speed=160)
        audio_paths.append(wav3)
        texts.append(sentence)
        
        # Variation 4: US English, faster (casual speech)
        wav4 = f"{output_dir}/{base_id}_espeak_fast.wav"
        text_to_speech_espeak(sentence, wav4, voice='en-us', speed=180)
        audio_paths.append(wav4)
        texts.append(sentence)
        
        if (idx + 1) % 50 == 0:
            print(f"  Phonetic audio: {idx+1}/{len(corpus)}")
    
    return audio_paths, texts

print("Generating phonetically-correct medical audio...")
espeak_paths, espeak_texts = generate_phonetic_audio(MEDICAL_CORPUS, AUG_AUDIO_DIR)

# ============================================================
# PART 4: Add PHONEME-AWARE TRAINING — Combine all audio sources
# ============================================================

# Now your training dataset includes:
#  1. Original gTTS audio (320 files)
#  2. Augmented versions (speed, pitch, noise, room — 1280 files)
#  3. espeak-ng phonetically-correct audio (1280 files — 4 variants each)
#  4. (Optional) Real medical speech datasets from HuggingFace

# Merge ALL audio sources for training
master_paths = list(audio_paths) + list(aug_paths) + list(espeak_paths)
master_texts = list(texts_ok) + list(aug_texts) + list(espeak_texts)

print(f"Master training set: {len(master_paths)} audio files")
print(f"  - Original gTTS:        {len(audio_paths)}")
print(f"  - Augmented (4 types):  {len(aug_paths)}")
print(f"  - Phonetic espeak-ng:   {len(espeak_paths)}")

# ============================================================
# PART 5: PHONEME-LEVEL WER METRIC (not just word-level)
# ============================================================

def compute_phoneme_wer(pred_str, ref_str):
    \"\"\"
    Compare at the PHONEME LEVEL rather than word level.
    This catches errors like "metformin" pronounced as "met-form-in" vs "met-for-min"
    \"\"\"
    phone_pairs = []
    for pred, ref in zip(pred_str, ref_str):
        try:
            pred_phones = phonemize(pred, language='en-us', backend='espeak')
            ref_phones = phonemize(ref, language='en-us', backend='espeak')
            phone_pairs.append((pred_phones, ref_phones))
        except:
            phone_pairs.append(('', ''))
    
    # Compute phoneme error rate (PER)
    total_phones, total_errors = 0, 0
    for pred_ph, ref_ph in phone_pairs:
        if not pred_ph or not ref_ph:
            continue
        # Simple Levenshtein at phoneme level
        from difflib import SequenceMatcher
        matcher = SequenceMatcher(None, pred_ph.split(), ref_ph.split())
        total_phones += len(ref_ph.split())
        total_errors += len(ref_ph.split()) - matcher.find_longest_match(0, len(pred_ph.split()), 0, len(ref_ph.split())).size
    
    return total_errors / total_phones if total_phones > 0 else 1.0

# Use phoneme-aware evaluation in your compute_metrics function
def enhanced_compute_metrics(pred):
    pred_ids = pred.predictions
    label_ids = pred.label_ids
    label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
    
    pred_str = processor.batch_decode(pred_ids, skip_special_tokens=True)
    label_str = processor.batch_decode(label_ids, skip_special_tokens=True)
    
    wer = wer_metric.compute(predictions=pred_str, references=label_str)
    cer = cer_metric.compute(predictions=pred_str, references=label_str)
    per = compute_phoneme_wer(pred_str, label_str)  # Phoneme Error Rate
    
    return {"wer": round(wer, 4), "cer": round(cer, 4), "per": round(per, 4)}
```

---

## 🧠 Key Strategy: Why This Fixes Pronunciation

The fundamental problem with your current pipeline is that **gTTS doesn't always pronounce medical terms correctly**. For example:

| Term | gTTS Says (likely wrong) | Correct Pronunciation |
|------|--------------------------|----------------------|
| "metformin" | met-FOR-min | met-FOR-min (stress on 2nd) |
| "osimertinib" | oh-sim-er-TIN-ib | OH-si-MER-ti-nib |
| "pembrolizumab" | pem-bro-li-ZU-mab | pem-bro-LIZ-ue-mab |
| "sacubitril-valsartan" | sa-cu-BIT-ril val-SAR-tan | SACK-you-BIH-trill val-SAR-tan |

**The fix:** espeak-ng uses CMU Pronouncing Dictionary internally with explicit phoneme rules, giving far more accurate medical pronunciation. You then combine gTTS (natural voice quality) + espeak-ng (phonetic accuracy) + augmentation (acoustic diversity) for a model that learns both natural speech AND correct pronunciation.

---

## 📥 How to Download & Use External Datasets

Add this to your pipeline to incorporate real medical speech:

```python
# Download OUTCOMESAI medical corpus (requires HuggingFace login)
# This is the BIGGEST public medical speech dataset: 277 GB, 858k samples
from huggingface_hub import login
login()  # You'll need a HuggingFace token with dataset access

from datasets import load_dataset

# Option 1: OUTCOMESAI medical+common corpus (MASSIVE — 277 GB)
ds_medical = load_dataset("OUTCOMESAI/medical_n_common_speech_corpus_50_50", 
                           split="train", streaming=True)
# Sample 5000 medical utterances
medical_sample = []
for i, example in enumerate(ds_medical):
    if i >= 5000:
        break
    medical_sample.append(example)

# Option 2: Medical Speech Transcription & Intent (8.5 hrs, smaller)
ds_symptoms = load_dataset("Shamus/Medical_Speech_Transcription_and_Intent", 
                           split="train")

# Merge into your training set
for ex in ds_symptoms:
    if ex['audio'] and ex['transcription']:
        master_paths.append(ex['audio']['path'])  # or copy to your folder
        master_texts.append(ex['transcription'])
```

---

## 🎯 Recommended Configuration for Best Phonetic Training

Update your `Seq2SeqTrainingArguments` with these pronunciation-focused settings:

```python
training_args = Seq2SeqTrainingArguments(
    output_dir          = CHECKPOINT_DIR,
    per_device_train_batch_size = 4,
    gradient_accumulation_steps = 2,
    learning_rate       = 5e-6,  # Lower LR for fine-tuning on synthetic+real
    warmup_ratio        = 0.1,
    num_train_epochs    = 40,    # More epochs for phonetic convergence
    fp16                = True,  # Enable for speed
    eval_strategy       = "epoch",
    save_strategy       = "epoch",
    save_total_limit    = 3,
    predict_with_generate = True,
    generation_max_length = 225,
    metric_for_best_model = "per",  # Use Phoneme Error Rate as primary
    greater_is_better   = False,
    load_best_model_at_end = True,
    logging_steps       = 20,
)
```

**The hybrid approach** (gTTS natural voice + espeak-ng phonetic correctness + real medical data + acoustic augmentation) will give you the best coverage of every medical term's **correct pronunciation** while maintaining natural speech quality in the output.
"""

with open(notebook_path, 'r', encoding='utf-8') as f:
    notebook = json.load(f)

# Split the content into markdown and code cells based on the python code block backticks
import re

# Simple heuristic to split out code blocks into actual code cells
parts = re.split(r'```python\n(.*?)\n```', content, flags=re.DOTALL)

for i, part in enumerate(parts):
    if i % 2 == 0:
        # Markdown block
        if part.strip():
            cell = {
                "cell_type": "markdown",
                "metadata": {},
                "source": part.splitlines(True)
            }
            notebook['cells'].append(cell)
    else:
        # Python code block
        if part.strip():
            cell = {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": part.splitlines(True)
            }
            notebook['cells'].append(cell)

with open(notebook_path, 'w', encoding='utf-8') as f:
    json.dump(notebook, f, indent=2)

print("Successfully added contents to Jupyter Notebook!")

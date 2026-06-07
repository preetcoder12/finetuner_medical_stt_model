import json, re

with open('medical_stt_final_clean.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

# The last 7 cells are the ones we just added
appended = nb['cells'][-7:]
orig = nb['cells'][:-7]

cell_intro_md = appended[0]
cell_part1_5_code = appended[1]
cell_why_md = appended[2]
cell_hf_code = appended[3]
cell_config_md = appended[4]
cell_args_code = appended[5]

# Find the cell indices in original notebook
# We know:
# Cell 11 is audio augmentation (end of master_paths creation)
# Cell 16 is compute_metrics
# Cell 17 is Seq2SeqTrainer

# Modify Cell 17
c17_text = "".join(orig[17]['source'])

# 1. We replace the `compute_metrics` reference to point to `enhanced_compute_metrics`
c17_text = c17_text.replace("compute_metrics  = compute_metrics,", "compute_metrics  = enhanced_compute_metrics,")

# 2. We don't want to use regex. Let's just split by "trainer = Seq2SeqTrainer("
parts = c17_text.split("trainer = Seq2SeqTrainer(")

# parts[0] contains the imports, DriveBackupCallback, and training_args definition.
# Let's replace the training_args definition with the one from cell_args_code
# Wait, cell_args_code['source'] has the new definition!

# Let's just build a new Cell 17 source
new_c17_source = """from transformers import Seq2SeqTrainingArguments, Seq2SeqTrainer, TrainerCallback
import shutil, os, glob

class DriveBackupCallback(TrainerCallback):
    def on_epoch_end(self, args, state, control, **kwargs):
        try:
            shutil.copytree(CHECKPOINT_DIR,
                "/content/drive/MyDrive/whisper_medical_backup",
                dirs_exist_ok=True)
            print(f"  Epoch {state.epoch:.0f} backed up to Drive ✓")
        except Exception as e:
            print(f"  Backup failed: {e}")

""" + "".join(cell_args_code['source']) + """
training_args.report_to = ["tensorboard"]
training_args.logging_dir = LOG_DIR
training_args.remove_unused_columns = False
training_args.gradient_checkpointing = False

trainer = Seq2SeqTrainer(""" + parts[1]

orig[17]['source'] = [line + '\n' for line in new_c17_source.split('\n')]

# Build the new cell list
new_cells = []
for i in range(len(orig)):
    new_cells.append(orig[i])
    if i == 11:
        # Right after audio augmentation, insert the phonemizer pipeline
        new_cells.append(cell_intro_md)
        new_cells.append(cell_part1_5_code)
        new_cells.append(cell_why_md)
        new_cells.append(cell_hf_code)
        new_cells.append(cell_config_md)

nb['cells'] = new_cells

with open('medical_stt_phonetic_ready.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=2)

print("Notebook successfully reordered into medical_stt_phonetic_ready.ipynb!")

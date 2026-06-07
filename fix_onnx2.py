import json
import os

def fix_notebook(file_path):
    if not os.path.exists(file_path):
        return
        
    with open(file_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)
        
    for cell in nb['cells']:
        if cell['cell_type'] == 'code':
            source = "".join(cell['source'])
            if '!optimum-cli export onnx' in source and '--library transformers' not in source:
                new_source = source.replace(
                    '--task automatic-speech-recognition {ONNX_FP32_DIR}',
                    '--task automatic-speech-recognition --library transformers {ONNX_FP32_DIR}'
                )
                cell['source'] = [line + '\n' for line in new_source.split('\n')]
                
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=2)
    print(f"Fixed --library argument in {file_path}")

fix_notebook('medical_stt_phonetic_ready.ipynb')
fix_notebook('medical_stt_final_clean.ipynb')

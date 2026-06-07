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
            if 'ORTModelForSpeechSeq2Seq.from_pretrained' in source and 'export=True' in source:
                # Replace with optimum-cli
                new_source = source.replace(
                    'model_onnx = ORTModelForSpeechSeq2Seq.from_pretrained(FINAL_DIR, export=True)',
                    '!optimum-cli export onnx -m {FINAL_DIR} --task automatic-speech-recognition {ONNX_FP32_DIR}'
                )
                new_source = new_source.replace(
                    'model_onnx = ORTModelForSpeechSeq2Seq.from_pretrained(\n    FINAL_DIR,\n    export=True\n)',
                    '!optimum-cli export onnx -m {FINAL_DIR} --task automatic-speech-recognition {ONNX_FP32_DIR}'
                )
                new_source = new_source.replace('model_onnx.save_pretrained(ONNX_FP32_DIR)', '')
                new_source = new_source.replace('from optimum.onnxruntime import ORTModelForSpeechSeq2Seq', '# from optimum.onnxruntime import ORTModelForSpeechSeq2Seq')
                
                # Reconstruct cell source
                cell['source'] = [line + '\n' for line in new_source.split('\n')]
                
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=2)
    print(f"Fixed ONNX export bug in {file_path}")

fix_notebook('medical_stt_phonetic_ready.ipynb')
fix_notebook('medical_stt_final_clean.ipynb')

import onnx
import onnxruntime as ort
import numpy as np

model_path = '/Users/officebox/Documents/onnx_medical_trained_model_demoapp/app/src/main/assets/encoder_model_int8.onnx'
model = onnx.load(model_path)

# Change shape of input_features to dynamic (batch, 80, seq_len)
model.graph.input[0].type.tensor_type.shape.dim[2].dim_param = 'seq_len'

# Save the modified model
onnx.save(model, 'encoder_dynamic.onnx')

try:
    session = ort.InferenceSession('encoder_dynamic.onnx')
    print("Success loading dynamic model!")
    
    # Try running inference with 2 seconds of audio (200 frames)
    dummy_input = np.random.randn(1, 80, 200).astype(np.float32)
    out = session.run(None, {'input_features': dummy_input})
    print("Success running inference with 200 frames! Shape:", out[0].shape)
except Exception as e:
    print("Failed:", e)


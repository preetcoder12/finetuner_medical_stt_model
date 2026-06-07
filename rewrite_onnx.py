import onnx

model_path = '/Users/officebox/Documents/onnx_medical_trained_model_demoapp/app/src/main/assets/encoder_model_int8.onnx'
model = onnx.load(model_path)

non_constants = [n for n in model.graph.node if n.op_type != 'Constant']
for i, node in enumerate(non_constants[:20]):
    print(f"Node {i}: {node.op_type} ({node.name}), inputs: {node.input}, outputs: {node.output}")

import onnx
model = onnx.load('/Users/officebox/Documents/onnx_medical_trained_model_demoapp/app/src/main/assets/encoder_model_int8.onnx.bak')
graph = model.graph
for init in graph.initializer:
    if init.name == 'onnx::Add_1271':
        print(init.name, init.dims)

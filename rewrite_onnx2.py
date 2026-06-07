import onnx
model = onnx.load('/Users/officebox/Documents/onnx_medical_trained_model_demoapp/app/src/main/assets/decoder_model_int8.onnx')
for input in model.graph.input:
    print(input.name, [dim.dim_param or dim.dim_value for dim in input.type.tensor_type.shape.dim])

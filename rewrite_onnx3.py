import onnx
model = onnx.load('/Users/officebox/Documents/onnx_medical_trained_model_demoapp/app/src/main/assets/encoder_model_int8.onnx')
for output in model.graph.output:
    print(output.name, [dim.dim_param or dim.dim_value for dim in output.type.tensor_type.shape.dim])

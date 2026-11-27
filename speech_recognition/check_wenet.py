# -*- coding: utf-8 -*-

from ais_bench.infer.interface import InferSession

model = InferSession(0, "offline_encoder.om")

print("\n========== MODEL INPUTS ==========")

for i, tensor in enumerate(model.get_inputs()):
    print("Input", i)
    print("  Name:", getattr(tensor, "name", "unknown"))
    print("  Shape:", getattr(tensor, "shape", "unknown"))
    print("  Datatype:", getattr(tensor, "datatype", "unknown"))

print("\n========== MODEL OUTPUTS ==========")

for i, tensor in enumerate(model.get_outputs()):
    print("Output", i)
    print("  Name:", getattr(tensor, "name", "unknown"))
    print("  Shape:", getattr(tensor, "shape", "unknown"))
    print("  Datatype:", getattr(tensor, "datatype", "unknown"))

import os
import sys

# Print python version
print(f"Python execution: {sys.executable}")
print(f"Python version: {sys.version}")

try:
    import tensorflow as tf
    print(f"TensorFlow version: {tf.__version__}")
    
    from ml import KerasCNNWrapper
    print("Successfully imported KerasCNNWrapper from ml.py")
    
    # Try creating a model
    model = KerasCNNWrapper(input_size=1000, num_classes=3)
    print("Successfully instantiated KerasCNNWrapper")
    
except Exception as e:
    print(f"ERROR: {e}")
    import traceback
    traceback.print_exc()

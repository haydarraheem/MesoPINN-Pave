"""
Test script to verify environment setup
"""

import sys

def test_python_version():
    assert sys.version_info >= (3, 10), "Python 3.10+ required"
    print(f"✓ Python {sys.version}")

def test_pytorch():
    import torch
    print(f"✓ PyTorch {torch.__version__}")
    print(f"  CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  CUDA version: {torch.version.cuda}")
        print(f"  GPU count: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")

def test_numpy():
    import numpy as np
    print(f"✓ NumPy {np.__version__}")

def test_pandas():
    import pandas as pd
    print(f"✓ Pandas {pd.__version__}")

def test_matplotlib():
    import matplotlib
    print(f"✓ Matplotlib {matplotlib.__version__}")

def test_shap():
    import shap
    print(f"✓ SHAP {shap.__version__}")

def test_tensorboard():
    import tensorboard
    print(f"✓ TensorBoard available")

def test_yaml():
    import yaml
    print(f"✓ PyYAML available")

def main():
    print("=" * 60)
    print("MesoPINN-Pave Installation Test")
    print("=" * 60)

    tests = [
        test_python_version,
        test_pytorch,
        test_numpy,
        test_pandas,
        test_matplotlib,
        test_shap,
        test_tensorboard,
        test_yaml,
    ]

    passed = 0
    failed = 0

    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"✗ {test.__name__}: {e}")
            failed += 1

    print("\n" + "=" * 60)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 60)

    if failed > 0:
        print("\nSome tests failed. Please install missing dependencies:")
        print("  pip install -r requirements.txt")
        sys.exit(1)
    else:
        print("\n✓ All tests passed! Environment is ready.")
        sys.exit(0)

if __name__ == '__main__':
    main()

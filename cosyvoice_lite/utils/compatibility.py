"""
Compatibility utilities for CosyVoice Lite
"""
import sys
import importlib
from typing import Tuple, List, Optional


def check_python_version() -> Tuple[bool, str]:
    """Check if Python version is compatible"""
    min_version = (3, 8)
    current_version = sys.version_info[:2]

    if current_version >= min_version:
        return True, f"Python {current_version[0]}.{current_version[1]} is compatible"
    else:
        return False, f"Python {current_version[0]}.{current_version[1]} < {min_version[0]}.{min_version[1]} (minimum required)"


def check_dependencies() -> Tuple[bool, List[str]]:
    """Check if all required dependencies are available"""
    required_packages = [
        'torch',
        'torchaudio',
        'numpy',
        'yaml',
        'hyperpyyaml'
    ]

    missing = []
    available = []

    for package in required_packages:
        try:
            importlib.import_module(package)
            available.append(package)
        except ImportError:
            missing.append(package)

    return len(missing) == 0, missing


def check_cosyvoice_compatibility() -> Tuple[bool, str]:
    """Check if CosyVoice components are available"""
    try:
        from cosyvoice.cli.cosyvoice import CosyVoice3
        from cosyvoice.cli.model import CosyVoice3Model
        from cosyvoice.cli.frontend import CosyVoiceFrontEnd
        return True, "CosyVoice components are available"
    except ImportError as e:
        return False, f"CosyVoice components not available: {str(e)}"


def check_optional_dependencies() -> dict:
    """Check optional dependencies"""
    optional_packages = {
        'vllm': 'VLLM acceleration',
        'modelscope': 'Model downloading',
        'onnxruntime': 'ONNX runtime'
    }

    status = {}
    for package, description in optional_packages.items():
        try:
            importlib.import_module(package)
            status[package] = {'available': True, 'description': description}
        except ImportError:
            status[package] = {'available': False, 'description': description}

    return status


def get_hardware_info() -> dict:
    """Get hardware information"""
    info = {
        'cuda_available': False,
        'cuda_devices': 0,
        'cpu_count': None
    }

    try:
        import torch
        info['cuda_available'] = torch.cuda.is_available()
        if info['cuda_available']:
            info['cuda_devices'] = torch.cuda.device_count()
    except ImportError:
        pass

    try:
        import os
        info['cpu_count'] = os.cpu_count()
    except:
        pass

    return info


def run_compatibility_check() -> dict:
    """Run complete compatibility check"""
    results = {}

    # Python version
    py_ok, py_msg = check_python_version()
    results['python'] = {'ok': py_ok, 'message': py_msg}

    # Required dependencies
    deps_ok, missing_deps = check_dependencies()
    results['dependencies'] = {
        'ok': deps_ok,
        'missing': missing_deps
    }

    # CosyVoice compatibility
    cv_ok, cv_msg = check_cosyvoice_compatibility()
    results['cosyvoice'] = {'ok': cv_ok, 'message': cv_msg}

    # Optional dependencies
    results['optional'] = check_optional_dependencies()

    # Hardware
    results['hardware'] = get_hardware_info()

    # Overall status
    results['overall_ok'] = py_ok and deps_ok and cv_ok

    return results


def print_compatibility_report():
    """Print detailed compatibility report"""
    results = run_compatibility_check()

    print("CosyVoice Lite Compatibility Report")
    print("=" * 40)

    # Python
    status = "✅" if results['python']['ok'] else "❌"
    print(f"{status} Python: {results['python']['message']}")

    # Dependencies
    if results['dependencies']['ok']:
        print("✅ Required dependencies: All available")
    else:
        print("❌ Missing dependencies:")
        for dep in results['dependencies']['missing']:
            print(f"   - {dep}")

    # CosyVoice
    status = "✅" if results['cosyvoice']['ok'] else "❌"
    print(f"{status} CosyVoice: {results['cosyvoice']['message']}")

    # Hardware
    hw = results['hardware']
    print(f"\n💻 Hardware:")
    print(f"   CPU cores: {hw.get('cpu_count', 'Unknown')}")
    if hw['cuda_available']:
        print(f"   ✅ CUDA: {hw['cuda_devices']} device(s)")
    else:
        print(f"   ❌ CUDA: Not available")

    # Optional dependencies
    print(f"\n📦 Optional packages:")
    for pkg, info in results['optional'].items():
        status = "✅" if info['available'] else "❌"
        print(f"   {status} {pkg}: {info['description']}")

    # Summary
    print(f"\n📊 Summary:")
    if results['overall_ok']:
        print("🎉 System is compatible with CosyVoice Lite!")
    else:
        print("⚠️ System has compatibility issues")
        print("Please install missing dependencies and ensure CosyVoice is available")

    return results


if __name__ == "__main__":
    print_compatibility_report()
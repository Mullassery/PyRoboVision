import copy

import numpy as np
from typing import Dict, Optional
from dataclasses import dataclass


@dataclass
class QuantizationConfig:
    enable_quantization: bool = True
    quantization_type: str = "int8"  # "int8" or "float16"
    calibration_samples: int = 100  # at most this many samples are used (static int8 only)
    per_channel: bool = True
    dynamic: bool = False  # True: quantize Linear/LSTM weights only, no calibration needed


class ModelOptimizer:
    def __init__(self, model=None, device: str = "cpu"):
        self.model = model
        self.device = device
        self.optimization_stats = {}
        self.quantization_config = None
        self.quantized_model = None

    def export_to_onnx(self, output_path: str, example_input: np.ndarray) -> Dict:
        try:
            import onnx
            import onnxruntime as ort
        except ImportError:
            raise ImportError("ONNX export requires: pip install onnx onnxruntime")

        if self.model is None:
            raise ValueError("Model not set. Initialize with model=<your_model>")

        try:
            import torch

            if isinstance(example_input, np.ndarray):
                example_input = torch.from_numpy(example_input).float()

            torch.onnx.export(
                self.model,
                example_input,
                output_path,
                verbose=False,
                input_names=["input"],
                output_names=["output"],
                opset_version=12,
            )

            session = ort.InferenceSession(output_path)

            self.optimization_stats["export_format"] = "onnx"
            self.optimization_stats["export_path"] = output_path
            self.optimization_stats["success"] = True

            return {
                "status": "success",
                "path": output_path,
                "format": "onnx",
            }

        except ImportError:
            raise ImportError("ONNX export requires PyTorch: pip install torch")

    def export_to_tensorrt(self, onnx_path: str, output_path: str, max_batch_size: int = 1) -> Dict:
        try:
            import tensorrt as trt
        except ImportError:
            raise ImportError("TensorRT export requires: pip install tensorrt")

        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)
        if hasattr(builder, "max_batch_size"):  # removed in newer TensorRT, where ONNX shapes decide
            builder.max_batch_size = max_batch_size

        network = builder.create_network(0)
        parser = trt.OnnxParser(network, logger)
        with open(onnx_path, "rb") as f:
            if not parser.parse(f.read()):
                raise RuntimeError("Failed to parse ONNX model")

        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1GB

        serialized_engine = builder.build_serialized_network(network, config)
        if serialized_engine is None:
            raise RuntimeError("TensorRT failed to build an engine from the ONNX model")

        with open(output_path, "wb") as f:
            f.write(serialized_engine)

        self.optimization_stats["export_format"] = "tensorrt"
        self.optimization_stats["export_path"] = output_path
        self.optimization_stats["success"] = True

        return {
            "status": "success",
            "path": output_path,
            "format": "tensorrt",
            "max_batch_size": max_batch_size,
        }

    @staticmethod
    def _serialized_size(model) -> int:
        import io

        import torch

        buffer = io.BytesIO()
        torch.save(model.state_dict(), buffer)
        return buffer.getbuffer().nbytes

    def quantize_model(
        self,
        config: QuantizationConfig,
        calibration_data: Optional[np.ndarray] = None,
    ) -> Dict:
        """Quantize a copy of the model into ``self.quantized_model`` and measure its size.

        ``self.model`` is left unchanged. Static int8 needs ``calibration_data``
        (one sample per row) and only quantizes layers PyTorch supports in
        eager mode. The returned sizes are the serialized weights before and
        after; check accuracy on your own data.

        Raises:
            ValueError: no model, an unsupported type, or static int8 without calibration data.
            RuntimeError: this PyTorch build has no int8 backend.
        """
        try:
            import torch
            import torch.ao.quantization as quantization
        except ImportError:
            raise ImportError("Quantization requires PyTorch: pip install torch")

        if self.model is None:
            raise ValueError("Model not set")

        self.quantization_config = config

        if not config.enable_quantization:
            return {"status": "skipped", "reason": "Quantization disabled"}

        original = copy.deepcopy(self.model).eval()

        if config.quantization_type == "float16":
            quantized = copy.deepcopy(original).half()
        elif config.quantization_type != "int8":
            raise ValueError(
                f"Unsupported quantization_type {config.quantization_type!r}; use 'int8' or 'float16'"
            )
        else:
            engines = torch.backends.quantized.supported_engines
            engine = next((e for e in ("x86", "fbgemm", "qnnpack") if e in engines), None)
            if engine is None:
                raise RuntimeError(f"this PyTorch build has no int8 backend (found {engines})")
            torch.backends.quantized.engine = engine

            if config.dynamic:
                quantized = quantization.quantize_dynamic(
                    copy.deepcopy(original), {torch.nn.Linear, torch.nn.LSTM}, dtype=torch.qint8
                )
            else:
                if calibration_data is None or len(calibration_data) == 0:
                    raise ValueError("static int8 quantization needs calibration_data (or set dynamic=True)")
                samples = torch.as_tensor(np.asarray(calibration_data)).float()[: config.calibration_samples]

                qconfig = quantization.get_default_qconfig(engine)
                observer = (
                    quantization.default_per_channel_weight_observer
                    if config.per_channel
                    else quantization.default_weight_observer
                )
                quantized = quantization.QuantWrapper(copy.deepcopy(original))
                quantized.qconfig = quantization.QConfig(activation=qconfig.activation, weight=observer)
                quantization.prepare(quantized, inplace=True)
                with torch.no_grad():
                    for i in range(len(samples)):
                        quantized(samples[i : i + 1])
                quantization.convert(quantized, inplace=True)

        self.quantized_model = quantized

        original_bytes = self._serialized_size(original)
        quantized_bytes = self._serialized_size(quantized)
        self.optimization_stats["quantization_type"] = config.quantization_type
        self.optimization_stats["quantized"] = True

        return {
            "status": "success",
            "quantization_type": config.quantization_type,
            "original_size_bytes": original_bytes,
            "quantized_size_bytes": quantized_bytes,
            "model_size_reduction": original_bytes / quantized_bytes,
        }

    def profile_inference(
        self,
        test_input: np.ndarray,
        num_iterations: int = 100,
    ) -> Dict:
        import time

        if self.model is None:
            raise ValueError("Model not set")

        try:
            import torch

            if isinstance(test_input, np.ndarray):
                test_input = torch.from_numpy(test_input).float()

            self.model.eval()

            with torch.no_grad():
                for _ in range(10):
                    self.model(test_input)

                latencies = []
                for _ in range(num_iterations):
                    start = time.perf_counter()
                    self.model(test_input)
                    end = time.perf_counter()
                    latencies.append((end - start) * 1000)

            latencies = np.array(latencies)

            profiling_stats = {
                "mean_latency_ms": float(np.mean(latencies)),
                "median_latency_ms": float(np.median(latencies)),
                "p95_latency_ms": float(np.percentile(latencies, 95)),
                "p99_latency_ms": float(np.percentile(latencies, 99)),
                "std_latency_ms": float(np.std(latencies)),
                "num_iterations": num_iterations,
            }

            self.optimization_stats["profiling"] = profiling_stats

            return profiling_stats

        except ImportError:
            raise ImportError("Profiling requires PyTorch: pip install torch")

    def estimate_memory(self) -> Dict:
        if self.model is None:
            raise ValueError("Model not set")

        try:
            import torch

            total_params = sum(p.numel() for p in self.model.parameters())
            total_bytes = sum(p.numel() * p.element_size() for p in self.model.parameters())

            return {
                "total_parameters": int(total_params),
                "total_memory_mb": float(total_bytes / (1024 ** 2)),
                "memory_per_param_bytes": float(total_bytes / (total_params + 1e-8)),
            }

        except ImportError:
            raise ImportError("Memory estimation requires PyTorch: pip install torch")

    def get_optimization_report(self) -> Dict:
        return {
            "device": self.device,
            "model_set": self.model is not None,
            "quantization_config": self.quantization_config.__dict__ if self.quantization_config else None,
            "optimization_stats": self.optimization_stats,
        }

    @staticmethod
    def compare_inference_speed(
        original_latency_ms: float,
        optimized_latency_ms: float,
    ) -> Dict:
        speedup = original_latency_ms / optimized_latency_ms
        reduction_pct = (1 - optimized_latency_ms / original_latency_ms) * 100

        return {
            "original_latency_ms": original_latency_ms,
            "optimized_latency_ms": optimized_latency_ms,
            "speedup_factor": float(speedup),
            "latency_reduction_percent": float(reduction_pct),
        }

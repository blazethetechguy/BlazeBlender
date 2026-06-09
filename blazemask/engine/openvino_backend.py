import logging
from pathlib import Path
from typing import Dict, Tuple, Any

import numpy as np

# Try to import OpenVINO. We'll wrap it in try-except in case it's not installed in the environment yet,
# but it is a required dependency.
try:
    from openvino.runtime import Core, CompiledModel, InferRequest
    OPENVINO_AVAILABLE = True
except ImportError:
    OPENVINO_AVAILABLE = False
    Core = Any
    CompiledModel = Any
    InferRequest = Any

logger = logging.getLogger(__name__)

class OpenVINOBackend:
    """
    Wraps the OpenVINO runtime Core.
    """
    def __init__(self, use_mock: bool = False):
        self.use_mock = use_mock
        self.models: Dict[str, CompiledModel] = {}
        if not self.use_mock and OPENVINO_AVAILABLE:
            self.core = Core()
            # Log available devices
            devices = self.core.available_devices
            logger.info(f"OpenVINO Available Devices: {devices}")
        elif not self.use_mock:
            logger.warning("OpenVINO not available. Falling back to mock backend.")
            self.use_mock = True

    def load_model(self, xml_path: Path, name: str, device: str = "AUTO") -> CompiledModel:
        """
        Loads an OpenVINO model from XML. Falls back to mock if file is missing.
        """
        if self.use_mock:
            logger.info(f"[Mock] Loading model '{name}' from {xml_path}")
            self.models[name] = "MockModel"
            return self.models[name]

        logger.info(f"Loading model '{name}' from {xml_path} to device {device}")
        try:
            if not xml_path.exists():
                raise FileNotFoundError(f"Model file not found: {xml_path}")
            model = self.core.read_model(model=xml_path)
            compiled_model = self.core.compile_model(model=model, device_name=device)
            self.models[name] = compiled_model
            return compiled_model
        except Exception as e:
            logger.warning(f"Failed to load OpenVINO model {name} from {xml_path}: {e}. Falling back to mock for this model.")
            self.models[name] = "MockModel"
            # It's important to flag use_mock so that subsequent infer calls on this model work
            # For robustness, we will check if the model is "MockModel" in the infer method as well
            return self.models[name]

    def infer(self, name: str, inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """
        Synchronous inference.
        """
        if name not in self.models:
            raise ValueError(f"Model '{name}' not loaded.")

        if self.use_mock or self.models[name] == "MockModel":
            # Return dummy masks based on model name
            return self._mock_infer(name, inputs)

        compiled_model = self.models[name]
        request = compiled_model.create_infer_request()

        # OpenVINO can accept dict mapping input names to np arrays
        request.infer(inputs)

        # Return outputs mapped by their string names
        results = {}
        for out in compiled_model.outputs:
            results[out.any_name] = request.get_tensor(out).data[:]
        return results

    def infer_async(self, name: str, inputs: Dict[str, np.ndarray]) -> Tuple[InferRequest, Any]:
        """
        Starts an asynchronous inference request.
        """
        if name not in self.models:
            raise ValueError(f"Model '{name}' not loaded.")

        if self.use_mock or self.models[name] == "MockModel":
            return "MockRequest", "MockKey"

        compiled_model = self.models[name]
        request = compiled_model.create_infer_request()
        request.start_async(inputs)
        return request, None

    def get_async_result(self, request: InferRequest) -> Dict[str, np.ndarray]:
        """
        Waits for and retrieves the result of an async inference request.
        """
        if self.use_mock:
            # Dummy result
            return self._mock_infer("mock", {})

        request.wait()

        # We need the compiled model to get output names easily, or we can just return by index
        # For simplicity, if we pass the request around, we can get outputs from request.model_outputs
        results = {}
        for out in request.model_outputs:
            results[out.any_name] = request.get_tensor(out).data[:]
        return results

    def _mock_infer(self, name: str, inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """
        Provides mock inference outputs for sandbox testing without real IR files.
        """
        logger.debug(f"[Mock] Inferencing model '{name}'")

        if "sam" in name.lower() or "segmentation" in name.lower():
            # Mock SAM output: [1, 1, 256, 256] mask and [1, 1] confidence
            mask = np.zeros((1, 1, 256, 256), dtype=np.float32)
            # Make a simple square in the middle
            mask[0, 0, 100:150, 100:150] = 10.0
            iou = np.array([[0.95]], dtype=np.float32)
            return {"masks": mask, "iou_predictions": iou}

        elif "cutie" in name.lower() or "propagation" in name.lower():
            # Mock Cutie output: similar mask
            mask = np.zeros((1, 1, 480, 854), dtype=np.float32)
            mask[0, 0, 200:300, 400:500] = 10.0
            return {"mask": mask}

        else:
            return {"output": np.zeros((1, 10), dtype=np.float32)}

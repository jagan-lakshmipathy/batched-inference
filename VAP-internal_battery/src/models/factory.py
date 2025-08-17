# from .ocr import PretrainedPaddleOcr
#from .detection import Detection

from .classification_models.batched_classifier_onnx import ONNXActivityClassifier
from .detection_models.batched_detection_onnx import ONNXDETRModel


class ONNXFactory:
    available_models = {
        "RTdetr_p2B": ONNXDETRModel,
        "Activity_Classifier" : ONNXActivityClassifier
    }
    
    @classmethod
    def create_model(cls, model_name, logger, config):
        return cls.available_models[model_name](logger, config)
import numpy as np
import onnxruntime as ort
from PIL import Image
from torchvision import transforms
import hashlib
import yaml

from ..base import Model

#This will have to be removed after a correct refactoring
from src.configs.classification_configs import activity_classifier_config_p2


class ONNXActivityClassifier(Model):
    def __init__(self, logger, config):
        super().__init__(logger, config)

        self.preprocess_config_path = config.preprocess_config
        self.model_path = config.model_path
        self.score_threshold = config.score_threshold

        #self.preprocess_ops, self.label_list = self.load_preprocess(self.preprocess_config_path)
        self.ort_session = self.load_model(self.model_path)

        # Define class labels
        self.classes = [
            "apply_glue", "flip_it_upside_down", "insert_burst_channel", "lock_the_fixture", "no_activity",
            "place_bottom_fixture_on_the_table", "pop_and_fill", "pull_out_the_retainer",
            "push_retainers", "put_cell_brick_inside_the_bottom_fixture", "put_fish_paper",
            "put_the_busbar_into_the_burst_channel_slots", "put_the_metal_clamp_on_top_of_cell_brick",
            "put_the_plastic_clamp_on_top_of_cell_brick", "put_top_fixture_on_top_of_cell_brick",
            "roll_fish_paper", "screw_pull", "screw_push"
        ]

    def load_preprocess(self, config_path):
        with open(config_path) as f:
            config = yaml.safe_load(f)
        return config['Preprocess'], config['label_list']

    def load_model(self, model_path):
        try:
            session = ort.InferenceSession(model_path, providers=['CUDAExecutionProvider'])  # or ['CPUExecutionProvider']
            self.logger.info(f"ONNX model loaded successfully: {model_path}")
            return session
        except Exception as e:
            self.logger.error(f"Failed to load ONNX model: {e}")
            raise

    def preprocess(self, frame):
        transform = transforms.Compose([
            transforms.Resize(activity_classifier_config_p2.img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                std=[0.229, 0.224, 0.225])
        ])
        frame = Image.fromarray(frame.astype(np.uint8))
        tensor = transform(frame).unsqueeze(0)  # Shape: [1, 3, H, W]
        return tensor.numpy()  # Convert to NumPy for ONNX Runtime

    def postprocess(self, output):
        exp_output = np.exp(output - np.max(output, axis=1, keepdims=True))
        probabilities = exp_output / np.sum(exp_output, axis=1, keepdims=True)
        predicted_class = np.argmax(probabilities, axis=1)[0]
        class_name = self.classes[predicted_class]
        return class_name, probabilities[0][predicted_class]

    def predict(self, frame_or_frames):
        input_name = self.ort_session.get_inputs()[0].name
        output_name = self.ort_session.get_outputs()[0].name

        if isinstance(frame_or_frames, list):
            labels = []
            confs = []
            for frame in frame_or_frames:
                input_data = self.preprocess(frame)
                outputs = self.ort_session.run([output_name], {input_name: input_data})
                label, conf = self.postprocess(outputs[0])
                labels.append(label)
                confs.append(conf)
            return labels, confs
        else:
            frame = frame_or_frames
            input_data = self.preprocess(frame)
            outputs = self.ort_session.run([output_name], {input_name: input_data})
            output = outputs[0]
            class_name, conf = self.postprocess(output)
            return class_name, conf

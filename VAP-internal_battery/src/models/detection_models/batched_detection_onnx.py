import cv2
import yaml
import onnxruntime as ort
import numpy as np

from ..base import Model


class ONNXDETRModel(Model):
    def __init__(self, logger, config):
        super().__init__(logger, config)

        self.preprocess_config_path = config.preprocess_config
        self.model_path = config.model_path
        self.score_threshold = config.score_threshold

        self.preprocess_ops, self.label_list = self.load_preprocess(self.preprocess_config_path)
        self.ort_session = self.load_model(self.model_path)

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
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        orig_shape = image.shape[:2]  # (H, W)

        for op in self.preprocess_ops:
            if op['type'] == 'Resize':
                target_size = op['target_size']
                image = cv2.resize(image, (target_size[1], target_size[0]), interpolation=cv2.INTER_CUBIC)

            elif op['type'] == 'NormalizeImage':
                mean = np.array(op['mean'], dtype=np.float32)
                std = np.array(op['std'], dtype=np.float32)
                is_scale = op.get('is_scale', True)
                image = image.astype(np.float32)
                if is_scale:
                    image /= 255.0
                image -= mean
                image /= std

            elif op['type'] == 'Permute':
                image = image.transpose((2, 0, 1))  # HWC to CHW

        image = np.expand_dims(image, axis=0).astype(np.float32)  # [1, 3, H, W]

        im_shape = np.array([[target_size[0], target_size[1]]], dtype=np.float32)
        scale_factor = np.array([[1.0, 1.0]], dtype=np.float32)

        input_dict = {
            'image': image,
            'im_shape': im_shape,
            'scale_factor': scale_factor
        }

        return input_dict, orig_shape

    def postprocess(self, output, orig_size):
        detections = output
        results = []

        for det in detections:
            cls_id, score, x1, y1, x2, y2 = det.tolist()
            if score < self.score_threshold:
                continue

            cls_id = int(cls_id)
            label = self.label_list[cls_id] if cls_id < len(self.label_list) else f"class_{cls_id}"
            box = [x1, y1, x2, y2]

            if orig_size:
                h, w = orig_size
                box[0] *= w / 640
                box[2] *= w / 640
                box[1] *= h / 640
                box[3] *= h / 640

            results.append({
                "label": label,
                "score": float(score),
                "bbox": box
            })

        return results

    def predict(self, frame_or_frames):
        # Supports single frame or batch of frames
        if isinstance(frame_or_frames, list):
            results = []
            for frame in frame_or_frames:
                input_dict, orig_shape = self.preprocess(frame)
                output = self.ort_session.run(None, input_dict)[0]
                result = self.postprocess(output, orig_shape)
                results.append({
                    "boxes": [r["bbox"] for r in result],
                    "labels": [r["label"] for r in result],
                    "scores": [r["score"] for r in result]
                })
            return results
        else:
            frame = frame_or_frames
            input_dict, orig_shape = self.preprocess(frame)
            output = self.ort_session.run(None, input_dict)[0]
            result = self.postprocess(output, orig_shape)
            return {
                "boxes": [r["bbox"] for r in result],
                "labels": [r["label"] for r in result],
                "scores": [r["score"] for r in result]
            }

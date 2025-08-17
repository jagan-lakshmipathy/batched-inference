import numpy as np
from PIL import Image
import json
import torch
from ..base import Model
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import models
from torchvision.models import  ResNet101_Weights
from ..utils.logger import log_model_loading




import os
os.environ['CUDA_LAUNCH_BLOCKING'] = "1"


class ActivityClassifier(Model):
    def __init__(self, logger, config):
        super().__init__(logger, config)
        
        self.model_path = self.config.model_path
        self.logger.info(f"Loading PytTorch {self.config.model_name} Activity Classication Model") 
        self.infer_size = (self.config.img_size[0], self.config.img_size[1])
        self.classes = self.config.classes
        # self.class_map_path = self.config.class_map_path
        # self.class_seq = self.get_class_seq()
        self.model = self.load_model()
        
        
    @log_model_loading 
    def load_model(self):
        model = models.resnet101(weights=None)
        num_ftrs = model.fc.in_features

        model.fc = nn.Sequential(
                nn.Dropout(p=0.2),
                # nn.Linear(num_ftrs, len(self.class_seq))
                nn.Linear(num_ftrs, len(self.classes))
            )
        
        model.load_state_dict(torch.load(self.model_path , map_location=torch.device('cuda')))
        model.eval()
        model.to('cuda')
        return model
    

    def get_class_seq(self):
        
        self.logger.info(f"Loading class map from : {self.class_map_path}") 
        with open(self.class_map_path, 'r') as file:
            data = json.load(file)

        return [key for key, value in sorted(data.items(), key=lambda item: item[1])]
        
    def predict_frame(self, image_tensor, device='cuda'):
        with torch.no_grad():
            outputs = self.model(image_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted_class = torch.max(probabilities, 1)
            predicted_label = self.class_seq[predicted_class.item()]
        return predicted_label
        
    def preprocess(self, frame):
        
        # Define image transformation
        transform = transforms.Compose([
            transforms.Resize(self.infer_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Convert numpy array to PIL image
        frame = Image.fromarray(frame.astype(np.uint8))
        
        return transform(frame).unsqueeze(0).to('cuda')
    
    
    def postprocess(self, output):
        output = output.to('cpu')
        probabilities = torch.nn.functional.softmax(output, dim=1)
        predicted_class = torch.argmax(probabilities, dim=1).item()
        # class_name = self.class_seq[predicted_class]
        class_name = self.classes[predicted_class]
        return class_name, probabilities[0][predicted_class].item()

    
    

        
    def predict(self, frame):
        
        frame = self.preprocess(frame)
        
        with torch.no_grad():
            output = self.model(frame)
        
        class_name, conf = self.postprocess(output)
        return class_name, conf
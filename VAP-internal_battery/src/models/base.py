from abc import ABC, abstractmethod

class Model(ABC):
    def __init__(self, logger, config):
        self.logger = logger
        self.config = config
        
    @abstractmethod
    def load_model(self, model):
        pass
    
    def preprocess(self):
        pass
    
    def postprocess(self):
        pass
        
    @abstractmethod
    def predict(self, frame):
        pass
    

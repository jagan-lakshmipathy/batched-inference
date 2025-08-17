from abc import ABC, abstractmethod
from .utils.video_utils import VideoManager

class BatteryPipeline(ABC):
    def __init__(self, logger, config):
        self.logger = logger
        self.config = config
            
        self.video_manager = VideoManager(logger, config)
        self.window_name = 'Live inference - {}'.format(self.config['pipeline_phase'])
        self.video_manager.read_video(self.config['video_src'], self.window_name)
        
    @abstractmethod    
    def main(self):
        pass
    
    
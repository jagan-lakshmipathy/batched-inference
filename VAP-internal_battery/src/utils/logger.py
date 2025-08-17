import os
import datetime
import functools
from loguru import logger

# -------- function to set the directory, file and formatter for logs --------#

## logger initialization function

def logger_init(log_dir,
                verbose):
    
    ## set the day for logger path
    cur_log_dir = os.path.join(log_dir,datetime.datetime.now().strftime("%Y_%m_%d")) 
    
    ## create the logger directory if it does not exist
    if not os.path.isdir(cur_log_dir):
        os.mkdir(cur_log_dir) 
        
    log_name = datetime.datetime.now().strftime("%H_%M_%S")+'.log' # set the logger filename
    log_file = os.path.join(cur_log_dir,log_name) # set the logger file
    
    ## logs will not be printed
    if not verbose:
        logger.remove(0)
        
    logger.add(log_file, rotation="500 MB", level="INFO") # initialize the logger
    
    return logger

def log_model_loading(func):
    
    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
        result = func(self, *args, **kwargs)
        
        if hasattr(self, 'model_path'):
            self.logger.info(f"{self.__class__.__name__} Model Loaded from -> {self.model_path}")
        else:
            self.logger.info(f"{self.__class__.__name__} Model Loaded")
        return result
    
    return wrapper

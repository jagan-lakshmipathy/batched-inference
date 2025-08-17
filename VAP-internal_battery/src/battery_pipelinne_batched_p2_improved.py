import os
import cv2
from tqdm import tqdm
from datetime import datetime, timedelta
import warnings
from collections import deque, Counter
warnings.filterwarnings('ignore')
#from playsound import playsound
import math
import json
from .base import BatteryPipeline
from .battery_busbar_qc import BusBarQC
from .models.factory import ModelFactory
from .configs.detection_configs import all_detection_configs
from .configs.classification_configs import activity_classifier_config_p2
from .utils.visualize import phase_2_viz
from .utils.data_collector import JSONLWriter
from .activity_status import  PostProcessSetDiff


class BatteryPipelinePhase_2_alt(BatteryPipeline):
    def __init__(self, logger, config):
        super().__init__(logger, config)
        
        vis_video_out_path, video_out_path, json_out_path = self.set_output_paths()
        
        self.endstate_busbar_detector = ModelFactory.create_model("RTdetr_p2B", self.logger, all_detection_configs['RTdetr_p2B_busbar'])
        self.endstate_retainer_detector = ModelFactory.create_model("RTdetr_p2B", self.logger, all_detection_configs['RTdetr_p2B_retainer'])
        # self.endstate_bubble_detector = ModelFactory.create_model("RTdetr_p2B", self.logger, all_detection_configs['RTdetr_p2B_bubble'])
        
        
        self.classifier  = ModelFactory.create_model("Activity_Classifier", self.logger, activity_classifier_config_p2)
        self.busbar_qc = BusBarQC(logger)
        
        self.video_manager.stride = 5
        if self.config['save_video']:
            self.writer = self.video_manager.init_video_writer(video_out_path)
            self.vis_video_writer = self.video_manager.init_video_writer(vis_video_out_path)


        self.jsonl_writer = JSONLWriter(json_out_path)
        
        
        self.verified_activity = set()

        self.busbar_bboxes, self.retainer_bboxes, self.bubble_bboxes = None, None, None
        

        self.sl_det_mapping = self.read_json(self.config['endstate_mapping'])
        self.sl_det_mapping = {k.replace(" ","_"): v for k, v in self.sl_det_mapping.items()}
        self.no_activity_name = "no_activity"
        self.last_activity_name = "lock_the_fixture"
        self.busbar_activity_name = ["put_the_busbar_into_the_burst_channel_slots"]
        self.retainer_activity_names = ["pull_out_the_retainer", "push_retainers", "screw_push", "screw_pull"]
        self.bubble_activity_names =  ["pop_and_fill"] #"put_cell_brick_inside_the_bottom_fixture"]
        self.req_activity = None
        
        self.pred_buffer =  deque(maxlen=10)
        self.pred_buffer.append(self.no_activity_name)

        self.class_conf_threshold = 0.0 # default 0.9, set to 0 to turn off

        self.last_frame_data, self.frame_data = None, None

        self.activity_seq_pass = True
        self.prev_activity = self.no_activity_name
        
        self.busbar_activity_checked, self.retainer_in_activity_checked, self.retainer_out_activity_checked, self.bubble_activity_checked= False, False, False, False

        self.ACTIVITY_SEQ = self.classifier.get_class_seq

        self.tracker = PostProcessSetDiff(self.ACTIVITY_SEQ, logger)
        
        #TODO 
        #Calibrate buffer threshold for each activity class
        self.ACTIVITY_THRESHOLD = {act:5 for act in self.ACTIVITY_SEQ + [self.no_activity_name]}
        
        self.serial = os.path.basename(self.config['output_dir']).split("_")[0]
        self.start_time = None
        self.timer = 0
        self.work_started = False

        
    def set_output_paths(self):
        out_path = self.config['output_dir']
        
        if os.path.isfile(self.config['video_src']):
            video_split_path, video_ext = os.path.splitext(self.config['video_src'])
            video_name = os.path.basename(video_split_path)         
        else:
            video_name = self.video_manager.get_curr_datetime
        
        vis_video_out_path = os.path.join(out_path, f"{self.config['pipeline_phase']}_" + video_name + "_visual.mp4")
        video_out_path = os.path.join(out_path, f"{self.config['pipeline_phase']}_" + video_name + ".mp4")
        json_out_path = os.path.join(out_path, f"{self.config['pipeline_phase']}_" + video_name + ".jsonl") 
        
        return vis_video_out_path, video_out_path, json_out_path
    
    
    def read_json(self, path):
        '''
        Read and return json files as dictionary
        '''
        if not os.path.exists(path):
            raise ImportError(f"The json file required does not exist at the path: {path}")
        with open(path, 'r') as file:
            data = json.load(file)

        return data
    
    def check_activity_change(self):

        # Get all the class counts
        frequencies = list(Counter(self.pred_buffer).values())

         # check if only one unique class is present
        if len(frequencies) == 1:
            self.current_activity = self.pred_buffer[0]

        # Check if all classes have same count
        elif all(f == frequencies[0] for f in frequencies):
            self.current_activity = self.prev_activity  

        else:
            # get the majority class in the buffer
            self.current_activity = max(set(self.pred_buffer), key=self.pred_buffer.count) 

        #check if there is activity change           
        if self.current_activity != self.prev_activity:  
            # Determine the majority class in the buffer
            class_counts = {cls_: self.pred_buffer.count(cls_) for cls_ in set(self.pred_buffer)}
            majority_class = max(class_counts, key=class_counts.get)
            majority_percentage = (self.pred_buffer.count(majority_class)/len(self.pred_buffer))*100
                    
            if majority_class in self.ACTIVITY_THRESHOLD.keys() and majority_percentage > self.ACTIVITY_THRESHOLD[majority_class]: 
                self.current_activity =  majority_class
                #self.play_audio_async(self.current_activity)
                self.logger.info(f"Activity changed : {self.prev_activity} -> {self.current_activity} at {self.video_manager.duration}")
                self.logger.info(f"Majority activity class in buffer: {majority_class} ({majority_percentage:.2f}%)")
                if majority_class != self.no_activity_name:
                    self.tracker.process_activity_status(majority_class)
                else:
                    self.logger.info("No activity detected!")
                    return  
                self.prev_activity = self.current_activity

            else:
                self.current_activity = self.prev_activity
    
            
    def _get_final_check(self, busbar_qc):

        # Return True if exactly 13 checks passed, otherwise return False
        if busbar_qc.pass_count == 13:
            return True

        if busbar_qc.fail_count >= 1:
            self.logger.info(f"Warning: {busbar_qc.fail_count} busbar(s) placed incorrectly!")

        elif busbar_qc.pass_count >= 1:
            self.logger.info(f"{busbar_qc.pass_count} busbar(s) placed correctly!")

        return False
        
    
    def main(self):
        for frame in tqdm(self.video_manager.get_frames(),
                          total= self.video_manager.total_frames, 
                          mininterval = 1, smoothing = 0.5,
                          unit = " frames", colour= "green", desc = "Battery Check -->"):
            
            vis_frame = frame.copy()
            
            if self.video_manager.current_frame_no % self.video_manager.stride == 0 or self.video_manager.current_frame_no == 1:

                activity, conf= self.classifier.predict(frame)
                self.pred_buffer.append(activity)

                self.check_activity_change()
                
                # add a timer
                if self.current_activity != self.no_activity_name and not self.work_started:
                    self.start_time = datetime.now()
                    self.work_started = True

                if self.current_activity != self.no_activity_name:
                    if self.current_activity in self.sl_det_mapping.keys():
                        self.check_activity_name = self.current_activity

                        # Select approproiate action based on endstate model and activity
                        if self.check_activity_name in self.busbar_activity_name and not self.busbar_activity_checked:
                            self.activity_type = "busbar"
                            #infer frame
                            self.frame_data = self.endstate_busbar_detector.predict(frame)
                        
                            if self.frame_data:
                                self.last_frame_data = self.frame_data
                                self.busbar_bboxes = self.frame_data['boxes'].tolist() 
                                                
                                self.busbar_qc.postprocess(self.frame_data)
                                if self._get_final_check(self.busbar_qc):
                                    self.verified_activity.add(self.sl_det_mapping[self.check_activity_name])
                                    self.logger.info(f"Activity type : {self.activity_type} verified endstate for activity : {self.check_activity_name}")
                                    self.busbar_activity_checked = True
                                    self.last_frame_data = None
                                
                            else:
                                self.logger.info(f"No detections for activity : {self.check_activity_name}")
                                # self.frame_data  = self.last_frame_data
                                self.frame_data  = None
                                
                    
                        elif self.check_activity_name in self.retainer_activity_names and not all([self.retainer_in_activity_checked, self.retainer_out_activity_checked]):


                            self.activity_type = "retainer"
                            #TODO : play reminder based on ret_type "in" or "out"
                            
                            #infer frame
                            self.frame_data = self.endstate_retainer_detector.predict(frame)

                            if self.frame_data:
                                self.last_frame_data = self.frame_data
                                self.retainer_bboxes = self.frame_data['boxes'].tolist()
                                
                                classes, _, _ = self.frame_data['classes'], self.frame_data['boxes'], self.frame_data['scores']
                                if self.check_activity_name == 'pull_out_the_retainer' or self.check_activity_name == 'screw_pull':
                                    if 'retainer_out' in classes and 'retainer_in' not in classes:
                                        self.verified_activity.add(self.sl_det_mapping[self.check_activity_name])
                                        self.logger.info(f"Activity type : {self.activity_type} verified endstate for activity : {self.check_activity_name}")
                                        self.retainer_out_activity_checked = True
                                        self.last_frame_data = None
                                        
                                        
                                if self.check_activity_name == 'push_retainers' or self.check_activity_name == 'screw_push':
                                    if 'retainer_out' not in classes and 'retainer_in' in classes:
                                        self.verified_activity.add(self.sl_det_mapping[self.check_activity_name])
                                        self.logger.info(f"Activity type : {self.activity_type} verified endstate for activity : {self.check_activity_name}")
                                        self.retainer_in_activity_checked = True
                                        self.last_frame_data = None
                                    
                            else:
                                self.logger.info(f"No detections for activity : {self.check_activity_name}")
                                # self.frame_data  = self.last_frame_data
                                self.frame_data  = None  


                    data = {"activity": self.current_activity,
                    "sequence":self.ACTIVITY_SEQ.index(self.current_activity),
                    "missing_activities": self.tracker.missing_activities,
                    "current-second": round(self.video_manager.duration_in_secs, 2) , "end_state": list(self.verified_activity),
                    "bboxes": {"busbar_bboxes": self.busbar_bboxes,
                            "retainer_bboxes": self.retainer_bboxes, 
                            "bubble_bboxes": self.bubble_bboxes},

                    "timestamp": self.video_manager.get_curr_datetime}
                    
                    self.jsonl_writer.write(data)

                                                                                                  
                else:
                    continue


            elif all([self.retainer_in_activity_checked , self.retainer_out_activity_checked , self.busbar_activity_checked]):
                self.frame_data = None

            elif self.current_activity not in self.retainer_activity_names + self.busbar_activity_name:
                self.frame_data = None

            elif self.current_activity in self.busbar_activity_name and self.busbar_activity_checked:
                 self.frame_data = None

            elif self.current_activity in self.retainer_activity_names and self.retainer_in_activity_checked and self.retainer_out_activity_checked: 
                self.frame_data = None
        
            else:
                self.frame_data =  self.last_frame_data

            # stop the timmer
            if self.current_activity == self.last_activity_name:
                self.work_started = False

            if self.start_time and self.work_started:
                self.timer = (datetime.now() - self.start_time)            
                self.timer = timedelta(seconds=round(self.timer.total_seconds()))
          
            
            vis_frame = phase_2_viz(self.frame_data, vis_frame, self.current_activity, self.tracker.is_correct, self.verified_activity, self.busbar_qc.pass_count, self.timer, self.serial)

            if self.config['show']:
                # Show the live webcam 
                cv2.imshow(self.window_name, vis_frame)
                # press "q" to exit
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            if self.config['save_video']:
                self.vis_video_writer.write(vis_frame)
                self.writer.write(frame)


        self.jsonl_writer.close()
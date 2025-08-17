import os
import cv2
from tqdm import tqdm
import warnings
from collections import deque, Counter
warnings.filterwarnings('ignore')
#from playsound import playsound
import math
import json
from .base import BatteryPipeline
from .battery_busbar_qc import BusBarQC
from .models.factory import ONNXFactory

from .configs.detection_configs import all_detection_configs
from .configs.detection_configs import ONNX_bubble_model_config, ONNX_retainer_model_config, ONNX_busbar_model_config
from .configs.classification_configs import activity_classifier_config_p2, ONNX_classify_model_config
from .utils.visualize import phase_2_viz
from .utils.data_collector import JSONLWriter
from .activity_status import  PostProcessSetDiff

from collections import OrderedDict


class BatteryPipelineBatchedPhase_2_alt(BatteryPipeline):
    def __init__(self, logger, config):
        super().__init__(logger, config)
        
        vis_video_out_path, video_out_path, json_out_path = self.set_output_paths()
        
        self.endstate_busbar_detector = ONNXFactory.create_model("RTdetr_p2B", self.logger, ONNX_busbar_model_config)
        self.endstate_retainer_detector = ONNXFactory.create_model("RTdetr_p2B", self.logger, ONNX_retainer_model_config)
        self.endstate_bubble_detector = ONNXFactory.create_model("RTdetr_p2B", self.logger, ONNX_bubble_model_config)
        
        self.classifier  = ONNXFactory.create_model("Activity_Classifier", self.logger, ONNX_classify_model_config)
        self.busbar_qc = BusBarQC(logger)
        
        self.video_manager.stride = 5
        if self.config['save_video']:
            self.writer = self.video_manager.init_video_writer(video_out_path)
            self.vis_video_writer = self.video_manager.init_video_writer(vis_video_out_path)


        self.jsonl_writer = JSONLWriter(self.config['output_dir'])
        
        self.activity_type = ""
        self.current_activity = ""
        self.verified_activity = set()

        self.busbar_bboxes, self.retainer_bboxes, self.bubble_bboxes = None, None, None
        

        self.sl_det_mapping = self.read_json(self.config['endstate_mapping'])
        self.sl_det_mapping = {k.replace(" ","_"): v for k, v in self.sl_det_mapping.items()}
        self.no_activity_name = "no_activity"
        self.busbar_activity_name = "put_the_busbar_into_the_burst_channel_slots"
        self.retainer_activity_names = ["pull_out_the_retainer", "push_retainers", "screw_push", "screw_pull"]
        self.bubble_activity_names =  ["pop_and_fill"] #"put_cell_brick_inside_the_bottom_fixture"]
        self.req_activity = None
        
        self.pred_buffer =  deque(maxlen=10)
        self.pred_buffer.append(self.no_activity_name)
        
        self.last_frame_data, self.frame_data = None, None

         

        self.activity_seq_pass = True
        self.prev_activity = self.no_activity_name
        
        self.busbar_activity_check, self.retainer_activity_check, self.bubble_activity_check= True, True, True

    


        self.ACTIVITY_SEQ = ["insert_burst_channel",
                            "flip_it_upside_down",
                            "push_retainers",
                            "screw_push",
                             "apply_glue",
                             "put_the_busbar_into_the_burst_channel_slots",
                             "place_bottom_fixture_on_the_table",
                             "put_cell_brick_inside_the_bottom_fixture",
                             "pop_and_fill",
                             "put_fish_paper",
                             "roll_fish_paper",
                             "put_top_fixture_on_top_of_cell_brick",
                             "screw_pull",
                             "pull_out_the_retainer",
                             "put_the_plastic_clamp_on_top_of_cell_brick",
                             "put_the_metal_clamp_on_top_of_cell_brick",
                             "lock_the_fixture",
                             ]


        self.tracker = PostProcessSetDiff(self.ACTIVITY_SEQ, logger)
        
        #TODO 
        #Calibrate buffer threshold for each activity class
        self.ACTIVITY_THRESHOLD = {
            "apply_glue": 5,
            "screw_pull": 5,
            "screw_push": 5,
            "no_activity": 5,
            "pop_and_fill": 5,
            "push_retainers": 5,
            "put_fish_paper": 5,
            "roll_fish_paper": 5,
            "lock_the_fixture": 5,
            "flip_it_upside_down": 5,
            "insert_burst_channel": 5,
            "pull_out_the_retainer": 5,
            "place_bottom_fixture_on_the_table": 5,
            "put_top_fixture_on_top_of_cell_brick": 5,
            "put_cell_brick_inside_the_bottom_fixture": 5,
            "put_the_metal_clamp_on_top_of_cell_brick": 5,
            "put_the_plastic_clamp_on_top_of_cell_brick": 5,
            "put_the_busbar_into_the_burst_channel_slots": 5
        }
        
    def set_output_paths(self):
        out_path = self.config['output_dir']
        
        if os.path.isfile(self.config['video_src']):
            video_split_path, video_ext = os.path.splitext(self.config['video_src'])
            video_name = os.path.basename(video_split_path)         
        else:
            video_name = self.video_manager.get_curr_datetime
        
        vis_video_out_path = os.path.join(out_path, f"{self.config['pipeline_phase']}_" + video_name + "_visual.mp4")
        video_out_path = os.path.join(out_path, f"{self.config['pipeline_phase']}_" + video_name + ".mp4")
        json_out_path = os.path.join(out_path, f"{self.config['pipeline_phase']}_" + video_name + ".json") 
        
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
                self.no_activity_buffer = []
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
    
    def _process_post_predict(self, activity_type, check_fn, bbox_attr, activity_flag_attr):
        if self.frame_data:
            self.last_frame_data = self.frame_data
            setattr(self, bbox_attr, self.frame_data['boxes'].tolist())

            if check_fn(self.frame_data):  # Call activity-specific check
                self.verified_activity.add(self.sl_det_mapping[self.check_activity_name])
                self.logger.info(f"Activity type : {activity_type} verified endstate for activity : {self.check_activity_name}")
                setattr(self, activity_flag_attr, False)
        else:
            self.logger.info(f"No detections for activity : {self.check_activity_name}")
            self.frame_data = self.last_frame_data


    def _busbar_post_predict(self):
        def check_fn(frame_data):
            self.busbar_qc.postprocess(frame_data)
            return self._get_final_check(self.busbar_qc)

        self._process_post_predict("busbar", check_fn, 'busbar_bboxes', 'busbar_activity_check')


    def _retainer_post_predict(self):
        def check_fn(frame_data):
            classes = frame_data['classes']
            if self.check_activity_name == 'pull_out_the_retainer':
                return 'retainer out' in classes
            elif self.check_activity_name == 'push_retainers':
                return 'retainer out' not in classes and 'retainer_in' in classes
            return False

        self._process_post_predict("retainer", check_fn, 'retainer_bboxes', 'retainer_activity_check')


    def _bubble_post_predict(self):
        if self.frame_data is None or 'classes' not in self.frame_data or len(self.frame_data['classes']) == 0:
            self.verified_activity.add(self.sl_det_mapping[self.check_activity_name])
            self.logger.info(f"Activity type : bubble verified endstate for activity : {self.check_activity_name}")
            self.bubble_activity_check = False
        else:
            self.last_frame_data = self.frame_data
            self.bubble_bboxes = self.frame_data['boxes'].tolist()

    def _predict_classification(self, frame_map, frame_buffer):
        frames = [frame_map[fid][0] for fid in frame_buffer]
        classes, _ = self.classifier.predict(frames)
        return classes

    def _predict_detection(self, frame_map, frame_buffer, activity_type):
        frames = [frame_map[fid][0] for fid in frame_buffer]

        # Map activity types to detector and post-processing function
        detection_config = {
            'busbar': {
                'detector': self.endstate_busbar_detector,
                'post_func': self._busbar_post_predict
            },
            'retainer': {
                'detector': self.endstate_retainer_detector,
                'post_func': self._retainer_post_predict
            },
            'bubble': {
                'detector': self.endstate_bubble_detector,
                'post_func': self._bubble_post_predict
            }
        }

        # Handle unknown activity types gracefully
        if activity_type in detection_config:

            # Run inference for the batch
            detector = detection_config[activity_type]['detector']
            post_func = detection_config[activity_type]['post_func']
            frames_data = detector.predict(frames)

            # Store predictions back into frame_map
            for fid, frame_data in zip(frame_buffer, frames_data):
                frame_map[fid][2] = frame_data

            # Run activity-specific postprocessing
            post_func()


        # Process each frame
        #for fid in range(frame_buffer[0], frame_buffer[-1] + 1):
        for fid in list(frame_map.keys()):
            cutoff = frame_buffer[-1]
            if fid > cutoff:
                break

            self.frame, self.vis_frame, self.frame_data = frame_map[fid]

            # Determine if verification passed
            if not (self.bubble_activity_check and self.retainer_activity_check and self.busbar_activity_check):
                self.frame_data = None
            else:
                self.frame_data = self.last_frame_data
 
            self.vis_frame = phase_2_viz(self.frame_data, self.vis_frame, self.current_activity, self.tracker.is_correct, self.verified_activity, self.busbar_qc.pass_count)

            # Optionally write to video
            if self.config['save_video']:
                self.vis_video_writer.write(self.vis_frame)
                self.writer.write(self.frame)

            # Clean up memory
            del frame_map[fid]


def main(self):
    buffer_map = OrderedDict()
    batch = []
    detection_batch = []
    previous_activity_type = ''
    current_activity = self.current_activity
    
    frame_iter = self.video_manager.get_frames()
    total_frames = self.video_manager.total_frames
    stride = self.video_manager.stride
    batch_size = self.video_manager.batch_size

    for frame in tqdm(frame_iter, total=total_frames, mininterval=1, smoothing=0.5,
                      unit=" frames", colour="green", desc="Battery Check -->"):

        frame_id = self.video_manager.current_frame_no - 1
        vis_frame = frame.copy()
        buffer_map[frame_id] = (frame, vis_frame, None)

        # Perform classification at the specified stride
        if frame_id % stride == 0 or frame_id == 0:
            batch.append(frame_id)

            if len(batch) == batch_size:
                activities = self._predict_classification(batch)

                for activity, fid in zip(activities, batch):
                    self.pred_buffer.append(activity)
                    self.check_activity_change()

                    current_activity = self.current_activity
                    self.activity_type = ""

                    if current_activity != self.no_activity_name:
                        if current_activity in self.sl_det_mapping:
                            self.check_activity_name = self.current_activity

                            if current_activity == self.busbar_activity_name and self.busbar_activity_check:
                                self.activity_type = "busbar"

                            if current_activity == self.retainer_activity_names and self.retainer_activity_check:
                                self.activity_type = "retainer"

                            if current_activity == self.bubble_activity_names and self.bubble_activity_check:
                                self.activity_type = "bubble"

                    # Detection batching logic
                    detection_switch_needed = (
                        len(detection_batch) > 0 and previous_activity_type != self.activity_type
                    )
                    detection_batch_full = len(detection_batch) == batch_size
                    if detection_switch_needed:
                        self._predict_detection(buffer_map, detection_batch, previous_activity_type)
                        detection_batch = []
                    detection_batch.append(fid)
                    if detection_batch_full:
                        self._predict_detection(buffer_map, detection_batch, previous_activity_type)
                        detection_batch = []

                    previous_activity_type = self.activity_type

                batch = []

    # Flush remaining detection batch
    if detection_batch:
        self._predict_detection(buffer_map, detection_batch, previous_activity_type)
    if buffer_map.keys():
        for fid in list(buffer_map.keys()):
            
            if current_activity != self.no_activity_name:
                if current_activity in self.sl_det_mapping:
                    if current_activity == self.busbar_activity_name and self.busbar_activity_check:
                        self.activity_type = "busbar"

                    if current_activity == self.retainer_activity_name and self.retainer_activity_check:
                        self.activity_type = "retainer"

                    if current_activity == self.bubble_activity_name and self.bubble_activity_check:
                        self.activity_type = "bubble"
            else:
                self.acitvity_type = ""
            self._predict_detection(buffer_map, [fid,], self.activity_type)

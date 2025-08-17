import os
import json
import datetime

class DataCollector:
    def __init__(self, video_manager, data_out_path, battery_manager=False):
        self.video_manager = video_manager
        self.battery_manager = battery_manager
        
        self.data_out_path = data_out_path
        self.cycle_out_path = os.path.splitext(data_out_path)[0] + "_cycles.json"
        
        self.data_store = {}
        self.cycle_store = {}
        self.cycle_count = 1


        self.id2coord = {1: (0, 5), 2: (0, 4), 3: (1, 5), 4: (1, 4),
                    5: (2, 5), 6: (2, 4), 7: (3, 5), 8: (3, 4), 
                    9: (0, 3), 10: (0, 2), 11: (1, 3), 12: (1, 2), 
                    13: (2, 3), 14: (2, 2), 15: (3, 3), 16: (3, 2),
                    17: (0, 1), 18: (0, 0), 19: (1, 1), 20: (1, 0),
                    21: (2, 1), 22: (2, 0), 23: (3, 1), 24: (3, 0)}

        self.coord2id = {v: k for k, v in self.id2coord.items()}
        
    def store_data_p0(self, frame_data, battery_status):
        frame_key = f"Frame_{self.video_manager.current_frame_no}"
        
        self.data_store[frame_key] = frame_data.copy()
        self.data_store[frame_key]['Time'] = self.video_manager.duration 
        
        if battery_status is not None:
            self.data_store[frame_key]['battery_status'] = "Battery Placed"
            self.data_store[frame_key]['dot_detected'] = battery_status.dot_detected
            self.data_store[frame_key]['voltage'] = battery_status.volt_values[-1]
            self.data_store[frame_key]['resistance'] = battery_status.resis_values[-1]
        else:
            self.data_store[frame_key]['battery_status'] = "Battery Not Palced"

    def store_data_p1(self):
        frame_key = f"Frame_{self.video_manager.current_frame_no}"
        
        self.data_store[frame_key]  = {}
        self.data_store[frame_key]['Time'] = self.video_manager.duration
        
        for id, battery in self.battery_manager.batteries.items():
            self.data_store[frame_key][f"Battery_{id}"] = {}
            self.data_store[frame_key][f"Battery_{id}"]["bbox"] = battery.bbox.tolist()
            self.data_store[frame_key][f"Battery_{id}"]["state"] = battery.current_state
            self.data_store[frame_key][f"Battery_{id}"]["seq_status"] = battery.stage_seq_pass

    
    def start_cycle(self):
        self.cycle_store[self.cycle_count] = {}
        self.cycle_store[self.cycle_count]['Start_Time'] = datetime.datetime.now().strftime("%H:%M:%S")
        self.cycle_store[self.cycle_count]["Start"] = self.video_manager.duration
        
    def end_cycle(self, failed_satus: bool):
        self.cycle_store[self.cycle_count]['End_Time'] = datetime.datetime.now().strftime("%H:%M:%S")
        self.cycle_store[self.cycle_count]["End"] = self.video_manager.duration
        self.cycle_store[self.cycle_count]["Status"] = "Failed" if failed_satus else "Passed"
        self.cycle_count += 1
        
    def dump_data(self):
        with open(self.data_out_path, 'w') as f:
            json.dump(self.data_store, f, indent=4)
        
        if self.cycle_store:
            out_cycle_json = {}
            date = datetime.date.today().strftime("%Y-%m-%d")
            out_cycle_json[date] = self.cycle_store
            with open(self.cycle_out_path, 'w') as f:
                json.dump(out_cycle_json, f, indent=4)


class JSONLWriter:
    def __init__(self, output_dir, filename="frame_data.jsonl"):
        self.output_dir = output_dir
        self.filename = filename
        self.filepath = os.path.join(self.output_dir, self.filename)
        self.file = None

    def _open_file(self):
        if self.file is None:
            # Ensure the directory exists
            os.makedirs(os.path.dirname(self.filepath), exist_ok=True)
            # Open file in append mode
            self.file = open(self.filepath, "w", encoding="utf-8")

    def write(self, data: dict):
        self._open_file()
        line = json.dumps(data)
        self.file.write(line + "\n")

    def close(self):
        if self.file:
            self.file.close()
            self.file = None

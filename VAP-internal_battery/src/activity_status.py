class ActivityStatusTracker:
    def __init__(self, activitiy_sequence, logger):
        """
        Initialize the activity sequence tracker.
        
        Args:
            num_activities: Total number of possible activities (default: 18)
        """
        self.logger = logger
        self.num_activities = len(activitiy_sequence)
        self.activity_names = activitiy_sequence #[f"act{i+1}" for i in range(num_activities)]
        
        # Initialize state variables
        self.current_activity_idx = 0  # Expected activity index
        self.sequence_correct = True   # Is the sequence currently correct?
        self.was_corrected = False     # Has the sequence been corrected after being incorrect?
        self.history = []              # Track activity history
        self.message = None
    
    def process_activity_status(self, activity_name):
        """
        Process a detected activity and check if it follows the correct sequence.
        
        Args:
            activity_name: Current activity detected
        
        Returns: None, if unknown or no activity detected
=        """
        # Add to history
        self.history.append(activity_name)
        
        # Get the index of the activity
        try:
            activity_idx = self.activity_names.index(activity_name)
        except:
            self.logger("Unknown or No Activity Detected!!")
            return
            
        
        # Check if the activity is in sequence
        was_correct_before = self.sequence_correct
        
        if activity_idx == self.current_activity_idx:
            # Correct activity in sequence
            self.current_activity_idx = (activity_idx + 1) % self.num_activities
            self.sequence_correct = True
        elif activity_idx < self.current_activity_idx:
            # Activity from earlier in the sequence
            self.sequence_correct = False
        elif activity_idx > self.current_activity_idx:
            # Activity from later in the sequence (out of order)
            self.sequence_correct = False
        
        # Check if sequence was corrected after being incorrect
        was_corrected_now = False
        if not was_correct_before and self.sequence_correct:
            was_corrected_now = True
            self.was_corrected = True
        
        # If the sequence becomes incorrect, reset the "was_corrected" flag
        if not self.sequence_correct:
            self.was_corrected = False
            
        
        self.message = self._generate_message(activity_name, self.sequence_correct, was_corrected_now)
        
    
    def _generate_message(self, activity_name, is_correct, was_corrected):
        """Generate a descriptive message about the current sequence state."""
        message = []
        if is_correct and not was_corrected:
             self.logger.info(f"Activity {activity_name} is in the correct sequence.")
             message.append(f"Activity {activity_name} is in the correct sequence.")
        elif is_correct and was_corrected:
            self.logger.info(f"Sequence has been corrected with {activity_name}.")
            message.append(f"Sequence has been corrected with {activity_name}.")
        else:
            expected = self.activity_names[self.current_activity_idx]
            self.logger.info(f"Incorrect sequence. Expected {expected} but got {activity_name}.")
            message.append(f"Incorrect sequence. Expected {expected} but got {activity_name}.")
            
        return '\n'.join(f"{item}" for item in message)


from .utils.post_process_utils import gen_dependency, generate_graph_New

class PostProcessSetDiff():
    def __init__(self, activitiy_sequence, logger):
        self.logger = logger
        
        self.dependencyMapping = gen_dependency(activitiy_sequence)
        self.Graph = generate_graph_New(self.dependencyMapping, [])
        first_activity = [node for node in self.Graph.nodes if self.Graph.in_degree(node) == 0][-1]
        
        self.activity_order_dict = {first_activity: 1}
        self.activity_order_list = [first_activity]

        self.missing_activities = []

        en = 1
        while True:
            successor_acts = list(self.Graph.successors(self.activity_order_list[-1]))
            if len(successor_acts) == 0:
                break
            else:
                en += 1
                self.activity_order_dict[successor_acts[0]] = en
                self.activity_order_list += successor_acts
        self.done_list = []

        self.is_correct = True
        pass

    def process_activity_status(self, present_activity):
        was_correct_before = self.is_correct

        self.done_list += [present_activity]
        crop_list = self.activity_order_list[:self.activity_order_dict[present_activity]]
        future_list = self.activity_order_list[self.activity_order_dict[present_activity]:]
        self.missing_activities = list(set(crop_list) - (set(self.done_list)) - set(future_list))

        if len(self.missing_activities) == 0:
            self.is_correct = True
            if was_correct_before:
                # Has been correct
                self.logger.info(f"Activity {present_activity} is in the correct sequence.")
                self.message = f"Activity {present_activity} is in the correct sequence."
            else:
                # Was corrected
                self.logger.info(f"Sequence has been corrected with {present_activity}.")
                self.message = f"Sequence has been corrected with {present_activity}."
        else:
            self.is_correct = False
            self.logger.info(f"Incorrect sequence. Got '{present_activity}' without missing activities: {self.missing_activities}.")
            self.message = f"Incorrect sequence. Got '{present_activity}' without missing activities: {self.missing_activities}."
        return


class PostProcessBatteryP5():
    def __init__(self, activitiy_sequence, logger):
        self.logger = logger

        self.activity_order_list = activitiy_sequence
        self.done_list = []
        self.done_records = []
        self.is_correct = True
        self.missing_activities = []
        pass

    def process_activity_status(self, present_activity):
        was_correct_before = self.is_correct
        
        
        self.done_list.extend([present_activity])
        self.done_records.extend([present_activity])

        crop_list = self.activity_order_list[:len(self.done_list)]
        future_list = self.activity_order_list[len(self.done_list):]
        self.is_correct = self.done_list[-1] == crop_list[-1]

        if self.is_correct:
            if was_correct_before:
                # Has been correct
                self.logger.info(f"Activity {present_activity} is in the correct sequence.")
                self.message = f"Activity {present_activity} is in the correct sequence."
            else:
                # Was corrected
                self.logger.info(f"Sequence has been corrected with {present_activity}.")
                self.message = f"Sequence has been corrected with {present_activity}."
        else:
            # Remove last activity since it was wrong
            wrong_act = self.done_list.pop(-1)
            if wrong_act in future_list:
                future_list2 = self.activity_order_list[len(crop_list)-1:]
                self.missing_activities = future_list2[:future_list2.index(wrong_act)]
                self.logger.info(f"Incorrect sequence. Got '{present_activity}' without missing activities: {self.missing_activities}.")
                self.message = f"Incorrect sequence. Got '{present_activity}' without missing activities: {self.missing_activities}."
            elif wrong_act in crop_list:
                self.logger.info(f"Incorrect sequence. Got '{present_activity}' which was previously already completed.")
                self.message = f"Incorrect sequence. Got '{present_activity}' which was previously already completed."                
        return

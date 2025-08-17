import numpy as np
#--------------------------------------------------------------------
# BusBarQC: Accumulates dot detections persistently across frames.

# Performs the following checks in order:
#   1. Base detection: A "base" must be detected.
#   2. Busbar count: Exactly 13 busbars must be detected.
#   3. Corner & Middle Checks:
#      - Corner Equality: After sorting busbars by the x-coordinate of their midpoints,
#        the areas of the leftmost and rightmost busbars must differ by no more than 15%
#        of their average.
#      - Middle Consistency: The 11 middle busbars must have areas whose deviation is within 15%
#        of their average.
#   4. Dynamic Placeholder Creation: Count how many busbars have midpoint y < base_y_mid.
#      If that count is either 7 (upper 7, lower 6) or 6 (upper 6, lower 7), create a dynamic placeholder.
#   5. Pairing & Alignment: Pair busbars with dot detections, segregate them (using base_y_mid),
#      compute alignment per slot, and update a persistent accumulated_alignment.
#--------------------------------------------------------------------
class BusBarQC:
    def __init__(self, logger=None, config=None):
        self.logger = logger
        self.config = config
        self.prev_mid_y = None
        # Persistent accumulated alignment state (will be set dynamically)
        self.accumulated_alignment = None
        self.pass_count = 0
        self.fail_count = 0

    def _get_midpoint(self, box):
        x1, y1, x2, y2 = box
        return (x1 + x2) / 2, (y1 + y2) / 2

    
    def _create_dynamic_placeholder(self, num_upper, num_lower):
        """Create a dynamic placeholder based on the given numbers of upper and lower slots."""
        return {
            "upper": [{"hole_detected": False, "pos": None, "isPass": False} for i in range(1, num_upper+1)],
            "lower": [{"hole_detected": False, "pos": None, "isPass": False} for i in range(1, num_lower+1)]
        }

    def _is_box_within(self, d1_box, d2_box):
        mid_x_d2, mid_y_d2 = self._get_midpoint(d2_box)
        return (d1_box[0] <= mid_x_d2 <= d1_box[2] and d1_box[1] <= mid_y_d2 <= d1_box[3])

    def _busbar_hsort(self, bbox_with_midpoint):
        return sorted(bbox_with_midpoint, key=lambda x: x[2][0])

    def _segregate_bboxes(self, bbox_list, ymid):
        upper_half = []
        lower_half = []
        for bbox_tuple in bbox_list:
            large_bbox = bbox_tuple[0]
            mid_x, mid_y = self._get_midpoint(large_bbox)
            bbox_with_midpoint = bbox_tuple + (np.array([mid_x, mid_y], dtype=np.float32),)
            if mid_y < ymid:
                upper_half.append(bbox_with_midpoint)
            else:
                lower_half.append(bbox_with_midpoint)
        return {"upper": self._busbar_hsort(upper_half), "lower": self._busbar_hsort(lower_half)}

    def check_alignment(self, segregated_boxes, current_alignment):
        """
        Fill in current_alignment based on segregated_boxes.
        Assumes current_alignment is created with the dynamic dimensions.
        """
        # Process upper group.
        for ind, (larger_bbox, smaller_bbox, _) in enumerate(segregated_boxes["upper"]):
            if smaller_bbox is not None:
                current_alignment["upper"][ind]["hole_detected"] = True
                x_min_larger, y_min_larger, x_max_larger, y_max_larger = larger_bbox
                x_min_smaller, y_min_smaller, x_max_smaller, y_max_smaller = smaller_bbox
                midpoint_x = x_min_smaller + (x_max_smaller - x_min_smaller) / 2
                midpoint_y = y_min_smaller + (y_max_smaller - y_min_smaller) / 2
                center_x = (x_min_larger + x_max_larger) / 2
                center_y = (y_min_larger + y_max_larger) / 2
                if midpoint_x < center_x and midpoint_y < center_y:
                    quadrant = 2
                elif midpoint_x >= center_x and midpoint_y < center_y:
                    quadrant = 1
                elif midpoint_x < center_x and midpoint_y >= center_y:
                    quadrant = 3
                else:
                    quadrant = 4
                if quadrant == 4:
                    current_alignment["upper"][ind]["isPass"] = True
                current_alignment["upper"][ind]["pos"] = quadrant

        # Process lower group.
        for ind, (larger_bbox, smaller_bbox, _) in enumerate(segregated_boxes["lower"]):
            if smaller_bbox is not None:
                current_alignment["lower"][ind]["hole_detected"] = True
                x_min_larger, y_min_larger, x_max_larger, y_max_larger = larger_bbox
                x_min_smaller, y_min_smaller, x_max_smaller, y_max_smaller = smaller_bbox
                midpoint_x = x_min_smaller + (x_max_smaller - x_min_smaller) / 2
                midpoint_y = y_min_smaller + (y_max_smaller - y_min_smaller) / 2
                center_x = (x_min_larger + x_max_larger) / 2
                center_y = (y_min_larger + y_max_larger) / 2
                if midpoint_x < center_x and midpoint_y < center_y:
                    quadrant = 2
                elif midpoint_x >= center_x and midpoint_y < center_y:
                    quadrant = 1
                elif midpoint_x < center_x and midpoint_y >= center_y:
                    quadrant = 3
                else:
                    quadrant = 4
                if quadrant == 2:
                    current_alignment["lower"][ind]["isPass"] = True
                current_alignment["lower"][ind]["pos"] = quadrant
                
                         
    def get_alignment(self, current_alignment):

        self.pass_count = 0
        self.fail_count = 0
        for half in current_alignment:
            for bar in  current_alignment[half]:
                if  bar['isPass']: # and bar['hole_detected']:
                    self.pass_count+=1
                elif not bar['hole_detected']:
                    pass
                else:
                    self.fail_count +=1
                    
                    
                
        

    def postprocess(self, output):
        """
        Process detection results and perform checks:
          1. Base detection: A "base" must be detected.
          2. Busbar count: atleast 1 busbar must be detected.
        """
        if output is None or 'classes' not in output or len(output['classes']) == 0:
            self.logger.info("No detections in the frame")
            return 
        classes, boxes, scores = output['classes'], output['boxes'], output['scores']

        # Check #1: Base detection.
        base_bbox_list = [box for box, clss, _ in zip(boxes, classes, scores) if clss == "base"]
        if len(base_bbox_list) == 0:
            self.logger.info("No base found")
            return
        base_bbox = base_bbox_list[0]
#        self.prev_mid_y = base_bbox
        base_y_mid = base_bbox[1] + (base_bbox[3] - base_bbox[1]) / 2

        # Group detections by class.
        grouped_detections = {}
        for box, clss, score in zip(boxes, classes, scores):
            if clss not in grouped_detections:
                grouped_detections[clss] = {'boxes': [], 'classes': [], 'scores': []}
            grouped_detections[clss]['boxes'].append(box)
            grouped_detections[clss]['classes'].append(clss)
            grouped_detections[clss]['scores'].append(score)

        #Check #2: Atleast 1 busbar.
        if "busbar" not in grouped_detections or len(grouped_detections["busbar"]['boxes']) == 0:
            num = len(grouped_detections.get("busbar", {"boxes": []})["boxes"])
            self.logger.info(f"Expected atleast 1 busbar, found {num}")
            return 
        busbar_boxes = grouped_detections["busbar"]['boxes']

  
        # --- Dynamic Placeholder Creation ---
        busbar_mid_y = [self._get_midpoint(b)[1] for b in busbar_boxes]
        count_upper = sum(1 for y in busbar_mid_y if y < base_y_mid)
        count_lower = sum(1 for y in busbar_mid_y if y > base_y_mid) 
            
        self.accumulated_alignment = self._create_dynamic_placeholder(count_upper, count_lower)


        # --- Pairing and Segregation ---
        dot_boxes = grouped_detections["dot"]['boxes'] if "dot" in grouped_detections else []
        paired_bboxes = []
        for large_bbox in busbar_boxes:
            matched_bbox = None
            for small_bbox in dot_boxes:
                if self._is_box_within(large_bbox, small_bbox):
                    matched_bbox = small_bbox
                    break
            paired_bboxes.append((large_bbox, matched_bbox))
        segregated_boxes = self._segregate_bboxes(paired_bboxes, base_y_mid)
        if len(segregated_boxes["upper"]) != count_upper or len(segregated_boxes["lower"]) != count_lower:
            self.logger.info(f"Segregation mismatch: expected upper={count_upper}, lower={count_lower}; got upper={len(segregated_boxes['upper'])}, lower={len(segregated_boxes['lower'])}")
            return
        
        self.check_alignment(segregated_boxes, self.accumulated_alignment)
        self.get_alignment(self.accumulated_alignment)


import cv2
import numpy as np

def draw_msg(frame, msg):
    cv2.putText(frame, msg, (50, 200), fontFace=3, color=(255, 255, 255), thickness=10, fontScale=5)
    
def draw_status(frame, battery_status):
    cv2.putText(frame, f"Battery In: {battery_status.battery_in}", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 6)
    # cv2.putText(frame, f"Max Voltage: {battery_status.max_voltage:.3f} V", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 6)
    # cv2.putText(frame, f"Voltage: {battery_status.median_voltage:.3f} V", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 6)
    cv2.putText(frame, f"Voltage: {battery_status.mid_voltage:.3f} V", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 6)
    cv2.putText(frame, f"Resistance: {battery_status.mid_resistance:.3f} mOhm", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 6)
    cv2.putText(frame, f"Dot Detected: {battery_status.dot_detected}", (50, 200), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 6)
    
def draw_boxes(frame_data, frame):
    for label, data in frame_data.items():
        if not data:
            continue
        if label == "LCD":
            continue
        x1, y1, x2, y2 = data['bbox']
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 4)    


# viz for p1b
def draw_status_dot(frame, battery_status):
    if battery_status:
        color = (0,255,0)
        cv2.putText(frame, "Valid Order", (530, 380), cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 4)
    else:
        color = (0,0,255)
        cv2.putText(frame, "Invalid Order", (530, 380), cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 4)

def draw_boxes_for_dot(frame_data, frame, score_threshold=0.5):
    if not frame_data:
        return frame
    boxes = frame_data['boxes']
    classes = frame_data['classes']
    scores = frame_data['scores']

    for i in range(len(boxes)):
        if scores[i] < score_threshold:
            continue

        x1, y1, x2, y2 = boxes[i].astype(int)
        label = classes[i]

        if label == "numbers":
            color = (255, 0, 0) 
        elif label == "dot":
            color = (0,255,0)
        else:
            color =(255,255,0)
        # text = f"{label} {scores[i]:.2f}"
        # text = f"{scores[i]:.2f}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)
        # cv2.putText(frame, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)

    return frame


import cv2

def phase_2_viz(frame_data, frame, activity_name=None, activity_seq_status=None, verified_activity = None, busbar_pass_count=None):
    
    height, width = frame.shape[:2]
    color = (50, 255, 0)
    fontScale =  1.3 if height > 1000 else 0.6
    thickness = 3 if height > 1000 else 2            # 2 for larger image, 1 for smaller
    activity_position = (int(width * 0.008), int(height * 0.033))
    line_spacing = int(height * 0.025 * thickness)
    validity_position = (int(width * 0.008), activity_position[1] + line_spacing)
    endstate_position = (int(width // 2), int(height * 0.033))
    busbar_position = (int(width * 0.8), int(height * 0.033))
    
    
    
    if frame_data:
        boxes = frame_data['boxes']

        for i in range(len(boxes)):

            x1, y1, x2, y2 = np.array(boxes[i]).astype(int)

            # Draw the bounding box and the label text
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    # Optionally add activity_name and qc_status to the frame
    if activity_name is not None:
        status_color =  (50, 225,  0) if activity_seq_status else  (0, 0, 255)
        cv2.putText(frame, f"Current Activity : {activity_name}", activity_position, cv2.FONT_HERSHEY_SIMPLEX, fontScale, status_color, thickness)
        cv2.putText(frame, f"Valid Status : {activity_seq_status}", validity_position, cv2.FONT_HERSHEY_SIMPLEX, fontScale, status_color, thickness)
        
    cv2.putText(frame, "End-state confirmed activities:",
            endstate_position,
            fontFace = cv2.FONT_HERSHEY_SIMPLEX,
            fontScale= fontScale, color=color, 
            thickness=thickness, lineType=cv2.LINE_AA)
    
    if len(list(verified_activity)) > 0:
        for i, text in enumerate(list(verified_activity)):
            position = (endstate_position[0], endstate_position[1] + 10 + (i+1) * line_spacing)
            cv2.putText(frame, text, position, 
                        fontFace = cv2.FONT_HERSHEY_SIMPLEX, 
                        fontScale=fontScale, color=color, thickness=thickness, 
                        lineType=cv2.LINE_AA)
    else:
        cv2.putText(frame, "None",
            (endstate_position[0], endstate_position[1] + line_spacing) ,
            fontFace = cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=fontScale, color=color, 
            thickness=thickness, lineType=cv2.LINE_AA)

    if busbar_pass_count is not None:
        busbar_status_color = (50, 225,  0) if busbar_pass_count == 13 else (0, 0, 255)
        cv2.putText(frame, f"Busbar status : {busbar_pass_count} / 13",
                    busbar_position,
                    fontFace = cv2.FONT_HERSHEY_SIMPLEX,
                    fontScale=fontScale, color=busbar_status_color, 
                    thickness=thickness, lineType=cv2.LINE_AA)



    return frame


def phase_4_viz(frame, current_activity, valid_status):
    
    height, width = frame.shape[:2]
    fontScale =  1.5 if height > 1000 else 0.8
    thickness = 3 if height > 1000 else 2             # 2 for larger image, 1 for smaller
    activity_position = (int(width * 0.008), int(height * 0.033))
    status_position = (int(width * 0.008), int(height * 0.033*2))
 
    if current_activity is not None:
        color =  (0, 225,  50) if valid_status else  (0, 0, 255)
        cv2.putText(frame, f"Current Activity : {current_activity}", activity_position, cv2.FONT_HERSHEY_SIMPLEX, fontScale, color, thickness)
        cv2.putText(frame, f"Valid Status : {valid_status}", status_position, cv2.FONT_HERSHEY_SIMPLEX, fontScale, color, thickness)
        
    return frame



def phase_5_viz(frame, current_activity, valid_status):
    
    height, width = frame.shape[:2]
    fontScale =  1.5 if height > 1000 else 0.8
    thickness = 3 if height > 1000 else 2             # 2 for larger image, 1 for smaller
    activity_position = (int(width * 0.008), int(height * 0.035))
    status_position = (int(width * 0.008), int(height * 0.035*2.3))
 
    if current_activity is not None:
        color =  (0, 225,  50) if valid_status else  (0, 0, 255)
        cv2.putText(frame, f"Current Activity : {current_activity}", activity_position, cv2.FONT_HERSHEY_SIMPLEX, fontScale, color, thickness)
        cv2.putText(frame, f"Valid Status : {valid_status}", status_position, cv2.FONT_HERSHEY_SIMPLEX, fontScale, color, thickness)
        
    return frame
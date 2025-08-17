from dataclasses import dataclass
from pyexpat import model
    
@dataclass
class MmdetModelCfg:
    classes: list 
    device: str
    confidence_threshold: float
    model_path: str 
    config_path: str 
    
@dataclass
class PPdetModelCfg:
    classes: list 
    device: str
    confidence_threshold: float
    model_path: str 
    param_path: str
    config_path: str 

@dataclass
class ONNXdetModelCfg:
    score_threshold: float
    model_path: str 
    preprocess_config: str

# frcnn_config = MmdetModelCfg(
#     model_path='checkpoints/frcnn_v3-1/best_coco_bbox_mAP_75_epoch_17.pth',
#     config_path='checkpoints/frcnn_v3-1/frcnn_cfg_v3-1.py',
#     classes=['Battery_in', 'Battery_out', 'Red_dot', 'LCD'],
#     device= "cuda",
#     confidence_threshold=0.7)

frcnn_config = MmdetModelCfg(
    model_path='checkpoints/p0/detection/frcnn_v3-1/best_coco_bbox_mAP_75_epoch_17.pth',
    config_path='checkpoints/p0/detection/frcnn_v3-1/frcnn_cfg_v3-1.py',
    classes=['Battery_in', 'Battery_out', 'Red_dot', 'LCD'],
    device= "cuda",
    confidence_threshold=0.7)

yolo_config = MmdetModelCfg(
    model_path='checkpoints/yolo/best_coco_bbox_mAP_75_epoch_30.pth',
    config_path='checkpoints/yolo/yolov3_d53_8xb8-ms-608-273e_coco.py',
    classes=['Battery_in', 'Battery_out', 'Red_dot', 'LCD'],
    device= "cuda",
    confidence_threshold=0.5)

frcnn_p1_model_config = MmdetModelCfg(
    model_path='checkpoints/p1/detection/frcnn_v1-0_battery_p1/best_coco_bbox_mAP_75_epoch_11.pth',
    config_path='checkpoints/p1/detection/frcnn_v1-0_battery_p1/battery_phase_1_frcnn_cfg_v1.py',
    classes=['Battery_out', 'Battery_in'],
    device= "cuda",
    confidence_threshold=0.5)

RTdetr_p1B_model_config = PPdetModelCfg(
    model_path="checkpoints/p1b/detection/rtdetr_hgnet/Hgnet_30_04_exported_models/rtdetr_hgnetv2_x_6x_coco_custom/model.pdmodel",
    config_path="checkpoints/p1b/detection/rtdetr_hgnet/Hgnet_30_04_exported_models/rtdetr_hgnetv2_x_6x_coco_custom/infer_cfg.yml",
    param_path="checkpoints/p1b/detection/rtdetr_hgnet/Hgnet_30_04_exported_models/rtdetr_hgnetv2_x_6x_coco_custom/model.pdiparams",
    classes = ["dot", "numbers"],
    device= "cuda",
    confidence_threshold=0.5)

RTdetr_p2B_busbar_model_config = PPdetModelCfg(
    model_path=  "data/checkpoints/detection/busbar/rtdetr_r101vd_6x_coco/model.pdmodel", 
    config_path= "data/checkpoints/detection/busbar/rtdetr_r101vd_6x_coco/infer_cfg.yml", 
    param_path="data/checkpoints/detection/busbar/rtdetr_r101vd_6x_coco/model.pdiparams",
    classes = ["base", "busbar", "dot"],
    device= "cuda",
    confidence_threshold=0.7)


RTdetr_p2B_retainer_model_config = PPdetModelCfg(
    model_path=  "data/checkpoints/detection/retainer/rtdetr_hgnetv2_x_6x_coco_retainer/model.pdmodel", 
    config_path= "data/checkpoints/detection/retainer/rtdetr_hgnetv2_x_6x_coco_retainer/infer_cfg.yml", 
    param_path="data/checkpoints/detection/retainer/rtdetr_hgnetv2_x_6x_coco_retainer/model.pdiparams",
    classes = ["retainer_in", "retainer_out"],
    device= "cuda",
    confidence_threshold=0.7)

RTdetr_p2B_bubble_model_config = PPdetModelCfg(
    model_path=  "data/checkpoints/detection/bubble/custom_rtdetr_bubble/model.pdmodel", 
    config_path= "data/checkpoints/detection/bubble/custom_rtdetr_bubble/infer_cfg.yml", 
    param_path="data/checkpoints/detection/bubble/custom_rtdetr_bubble/model.pdiparams",
    classes = ["base", "bubble", "gap"],
    device= "cuda",
    confidence_threshold=0.7)

ONNX_busbar_model_config = ONNXdetModelCfg(
    model_path="/workspace/video_data/checkpoints/detection/busbar/rtdetr_r101vd_6x_coco/rtdetr_busbar_detector.onnx",
    preprocess_config="video_data/checkpoints/detection/busbar/rtdetr_r101vd_6x_coco/infer_cfg.yml",
    score_threshold=0.5
)
ONNX_bubble_model_config = ONNXdetModelCfg(
    model_path="/workspace/video_data/checkpoints/detection/bubble/custom_rtdetr_bubble/rtdetr_bubble_detector.onnx",
    preprocess_config="video_data/checkpoints/detection/bubble/custom_rtdetr_bubble/infer_cfg.yml",
    score_threshold=0.5
)
ONNX_retainer_model_config = ONNXdetModelCfg(
    model_path="/workspace/video_data/checkpoints/detection/retainer/rtdetr_hgnetv2_x_6x_coco_retainer/rtdetr_retainer_detector.onnx",
    preprocess_config="video_data/checkpoints/detection/retainer/rtdetr_hgnetv2_x_6x_coco_retainer/infer_cfg.yml",
    score_threshold=0.5
) 

all_detection_configs = {
    "yolov3": yolo_config,
    "frcnn_p0": frcnn_config,
    'frcnn_p1': frcnn_p1_model_config,
    "RTdetr_p1B": RTdetr_p1B_model_config,
    "RTdetr_p2B_busbar" : RTdetr_p2B_busbar_model_config,
    "RTdetr_p2B_retainer" : RTdetr_p2B_retainer_model_config,
    "RTdetr_p2B_bubble" : RTdetr_p2B_bubble_model_config
}
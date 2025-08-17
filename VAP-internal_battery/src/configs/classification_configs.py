from dataclasses import dataclass, field
from typing import List, Optional

@dataclass
class ClassificationCfg:
    model_name: str
    model_path: str
    class_map_path: str
    device: str
    img_size: tuple
    classes: Optional[List[str]] = field(default=None)


@dataclass
class ONNXClassificationCfg:
    score_threshold: float
    model_path: str 
    preprocess_config: str
    
state_efficientnet_config = ClassificationCfg(
    model_name="EfficientNetV2",
    model_path="checkpoints/p1/classification/efficientnet/EfficientNetV2_14_v4.pth",
    # classes=["Plastic", "Fish_paper", "Fish_paper_glue", "Battery_in", "Glue"],
    classes=["Battery_in", "Glue", "Plastic", "Fish_paper", "Fish_paper_glue"],
    class_map_path = None,
    device="cuda",
    img_size=(300, 300)
)

activity_classifier_config_p2 = ClassificationCfg(
    model_name="Resnet101",
    # model_path="/media/nas/AI_experimentation/chethana/Phase4_classification_models_26_05_7_frames_2/resnet101_101_epoch_Phase4_model_classifier.pth",
    model_path="data/checkpoints/classification/resnet101/p2_resnet101_model.pth",
    
    class_map_path = "data/checkpoints/classification/resnet101/class_map.json",

    classes=["apply_glue", "flip_it_upside_down", "insert_burst_channel", "lock_the_fixture", "no_activity",
             "place_bottom_fixture_on_the_table", "pop_and_fill", "pull_out_the_retainer",
             "push_retainers", "put_cell_brick_inside_the_bottom_fixture", "put_fish_paper",
             "put_the_busbar_into_the_burst_channel_slots", "put_the_metal_clamp_on_top_of_cell_brick",
             "put_the_plastic_clamp_on_top_of_cell_brick", "put_top_fixture_on_top_of_cell_brick", "roll_fish_paper", "screw_pull", "screw_push"],

    device="cuda",
    img_size=(224, 224)
)


activity_classifier_config_p4 = ClassificationCfg(
    model_name="Resnet101",
    # model_path="/media/nas/AI_experimentation/chethana/Phase4_classification_models_26_05_7_frames_2/resnet101_101_epoch_Phase4_model_classifier.pth",
    model_path="checkpoints/p4/classification/resnet101/resnet101_101_epoch_Phase4_model_classifier_new.pth",
    
    # class_map_path = "checkpoints/p4/classification/resnet101/class_map.json",
    class_map_path = None,

    classes=["apply_glue_for_plastic_support_or_battery_cell", "apply_loctite_to_screws",
    "no_activity", "place_plastic_supports", "put_flex_boards",
    "put_the_top_cover", "screw_all_bolts", "tighten_screw_bolts_using_torque_wrench"
    ],

    
    device="cuda",
    img_size=(224, 224)
)


activity_classifier_config_p5 = ClassificationCfg(
    model_name="Resnet101",
    # model_path="/media/nas/Phase5_model_results/set2_23_05_2025/p5data_final_3frames_affine_jitter.pth",
    # model_path="checkpoints/p5/classification/resnet101/p5data_final_3frames_affine_jitter.pth",
    model_path="checkpoints/p5/classification/resnet101/p5data_final_3frames_resized_affine_Vid_124002_and_5_activities_dropped.pth",
    # class_map_path = "checkpoints/p5/classification/resnet101/class_map.json",
    class_map_path = None,

    classes=[
        # 'apply_glue_and_loctite_on_terminal', 
        'clean_excessive_glue', 
        'glue_on_back_flange', 
        'glue_on_front_flange', 
        'glue_on_top_of_burst_channel', 
        'install_aluminum_case', 
        'install_bottom_plastic_extrusion', 
        'install_left_transfer_plate', 
        'install_right_transfer_plate', 
        # 'install_the_terminals_into_left_terminal_busbar', 
        # 'install_the_terminals_into_right_terminal_busbars', 
        'install_top_plastic_extrusion', 
        'lock_the_clamp', 
        'move_battery_out', 
        'no_activity', 
        'pull_battery_to_pass_the_edge', 
        'pull_out_battery', 
        'push_battery_against_the_fixture', 
        'put_battery_brick_on_to_the_station', 
        'put_green_fiber_glass_on_the_left_side', 
        'put_green_fiber_glass_on_the_right_side', 
        'put_hand_clamp_on_the_left', 
        'put_hand_clamp_on_the_right', 
        'put_left_aluminum_endcap', 
        'put_left_plastic_endcap', 
        'put_right_aluminum_endcap', 
        'put_right_plastic_endcap_in_insert_rigid_flex_into_the_holes', 
        'remove_clamp', 
        'remove_left_transfer_plate', 
        'remove_right_transfer_plate', 
        'rotate_180_horizonal_rigid_flex_on_right_side', 
        'rotate_90-degree_inward', 
        'rotate_90-degree_outward', 
        'rotate_battery_90-degree_outward', 
        'squeeze_the_case', 
        'tape_rigid_flex_down_to_the_endcap', 
        'tighten_2_bolts_on_the_side_left', 
        'tighten_2_bolts_on_the_side_right', 
        'tighten_2_bolts_on_the_top_left', 
        'tighten_2_bolts_on_the_top_right', 
        # 'use_torque_screwdriver_to_tighten_left_terminal', 
        # 'use_torque_screwdriver_to_tighten_right_terminal',
    ],
    
    device="cuda",
    img_size=(224, 224)
)

ONNX_classify_model_config = ONNXClassificationCfg(
    model_path="/workspace/video_data/checkpoints/classification/classifier.onnx",
    preprocess_config="video_data/checkpoints/detection/busbar/rtdetr_r101vd_6x_coco/infer_cfg.yml",
    score_threshold=0.5
)




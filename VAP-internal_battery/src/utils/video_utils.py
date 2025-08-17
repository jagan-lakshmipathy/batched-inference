import cv2
from datetime import datetime

class VideoManager:
    def __init__(self, logger, config: dict):
        self.logger = logger
        self.config = config
        self.current_frame_no = 0
        self.video_path = None
        self.output_path = None
        self.writer = None
        self.cap = None

        self._fps = None
        self._total_frames = None
        self._shape = None
        self._stride = None

        self.batch_size = 10  # 🎯 Number of frames to fetch per batch

    def read_video(self, video_path: str, window_name: str = "Video"):
        self.video_path = video_path
        self.cap = cv2.VideoCapture(video_path)

        if not self.cap.isOpened():
            self.logger.error(f"Unable to open video: {video_path}")
            raise IOError(f"Unable to open video: {video_path}")

        self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        if self.config.get('show', False):
            self._setup_window(window_name)

        self.logger.info(f"Reading video: {video_path}")
        self.logger.info(f"Current resolution: {self.shape}")

    def _setup_window(self, window_name: str):
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    def init_video_writer(self, output_path: str):
        self.output_path = output_path
        width, height = int(self.shape[0]), int(self.shape[1])
        self.writer = cv2.VideoWriter(
            output_path,
            cv2.VideoWriter_fourcc(*'mp4v'),
            self.fps,
            (width, height)
        )

        if not self.writer.isOpened():
            self.logger.error(f"Unable to create video writer: {output_path}")
            raise IOError(f"Unable to create video writer: {output_path}")

        self.logger.info(f"Writing video to: {output_path}")
        return self.writer

    def get_frames(self):
        while True:
            ret, frame = self.cap.read()
            if not ret:
                if self.current_frame_no + 1 >= self.total_frames and self.total_frames > 1:
                    self.logger.info("End of video file, proceeding to last batch calculations")
                    break
                else:
                    self.logger.warning(f"Unable to read frame {self.current_frame_no}, skipping.")
                    self.current_frame_no += 1
                    continue

            self.current_frame_no += 1
            yield frame

    def get_batch(self):
        batch = []
        while len(batch) < self.batch_size:
            ret, frame = self.cap.read()
            if not ret:
                if self.current_frame_no + 1 >= self.total_frames and self.total_frames > 1:
                    self.logger.info("End of video reached while fetching batch")
                    break
                else:
                    self.logger.warning(f"Failed to read frame {self.current_frame_no}, skipping.")
                    self.current_frame_no += 1
                    continue

            self.current_frame_no += 1
            if self.current_frame_no % self.video_manager.stride == 0 or self.current_frame_no == 1:
                batch.append(frame)

        self.logger.info(f"Batch retrieved: {len(batch)} frames (Target: {self.batch_size})")
        return batch

    def set_start_frame(self, frame_no: int):
        self.logger.info(f"Setting start frame to: {frame_no}")
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)

    def get_frame(self, frame_no: int):
        if not (0 <= frame_no < self.total_frames):
            raise IndexError("Index out of range.")

        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
        ret, frame = self.cap.read()

        if not ret:
            raise ValueError(f"Error reading frame at index {frame_no}")
        return frame

    def release(self):
        self.logger.info(f"Releasing video resources for: {self.video_path}")
        if self.cap:
            self.cap.release()
        if self.writer:
            self.writer.release()
            self.logger.info(f"Output video written to: {self.output_path}")

    # 📈 Properties
    @property
    def fps(self) -> float:
        if self._fps is None:
            self._fps = self.cap.get(cv2.CAP_PROP_FPS)
        return self._fps

    @property
    def total_frames(self) -> int:
        if self._total_frames is None:
            self._total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        return self._total_frames

    @property
    def shape(self) -> tuple:
        if self._shape is None:
            self._shape = (
                self.cap.get(cv2.CAP_PROP_FRAME_WIDTH),
                self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            )
        return self._shape

    @property
    def stride(self) -> int:
        return self._stride if self._stride else 1

    @stride.setter
    def stride(self, stride_val: int):
        self._stride = int(self.fps / stride_val)
        self.logger.info(f"Setting stride to: {self._stride} for {self.fps} fps, {stride_val} frames/sec")

    @property
    def duration_in_secs(self) -> float:
        return self.current_frame_no / self.fps

    @property
    def duration(self) -> str:
        seconds = int(self.duration_in_secs)
        return f"{seconds // 3600:02}:{(seconds % 3600) // 60:02}:{seconds % 60:02}"

    @property
    def progress(self) -> int:
        return min(int((self.current_frame_no / self.total_frames) * 100), 98)

    @property
    def get_curr_datetime(self) -> str:
        return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

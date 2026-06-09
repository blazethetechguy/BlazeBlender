import subprocess
import numpy as np
import logging
from pathlib import Path
from typing import Iterator, Optional, List

logger = logging.getLogger(__name__)

class VideoIO:
    def __init__(self):
        self.qsv_available = self._check_qsv_support()

    def _check_qsv_support(self) -> bool:
        """
        Check if FFmpeg was built with Intel Quick Sync support.
        """
        try:
            result = subprocess.run(
                ["ffmpeg", "-encoders"],
                capture_output=True,
                text=True,
                check=True
            )
            return "h264_qsv" in result.stdout
        except (subprocess.CalledProcessError, FileNotFoundError):
            return False

    def open_video(self, path: Path) -> Iterator[np.ndarray]:
        """
        Opens a video using FFmpeg and yields BGR frames.
        Dynamically uses QSV hardware acceleration if available.
        """
        if not path.exists():
            raise FileNotFoundError(f"Video file not found: {path}")

        # Get video dimensions using ffprobe
        probe_cmd = [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height",
            "-of", "csv=s=x:p=0",
            str(path)
        ]
        try:
            probe_out = subprocess.check_output(probe_cmd, text=True).strip()
            width_str, height_str = probe_out.split("x")
            self.width, self.height = int(width_str), int(height_str)
        except Exception as e:
            logger.error(f"Failed to probe video dimensions: {e}")
            raise

        cmd = ["ffmpeg"]

        # Add QSV decode flags if available
        if self.qsv_available:
            cmd.extend(["-hwaccel", "qsv", "-c:v", "h264_qsv"])

        cmd.extend([
            "-i", str(path),
            "-f", "image2pipe",
            "-pix_fmt", "bgr24",
            "-vcodec", "rawvideo",
            "-"
        ])

        logger.info(f"Opening video with FFmpeg: {' '.join(cmd)}")
        self.process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=10**8
        )

        frame_size = self.width * self.height * 3

        while True:
            raw_image = self.process.stdout.read(frame_size)
            if not raw_image or len(raw_image) != frame_size:
                break

            # Convert raw bytes to numpy array
            frame = np.frombuffer(raw_image, dtype=np.uint8).reshape((self.height, self.width, 3))
            yield frame

        self.process.stdout.close()
        self.process.wait()

    def write_video(self, frames: List[np.ndarray], out_path: Path):
        """
        Writes a sequence of frames (with alpha channel) to a PNG sequence.
        Although named 'write_video', the spec requests PNG sequence export.
        """
        out_path.mkdir(parents=True, exist_ok=True)
        logger.info(f"Exporting {len(frames)} frames to {out_path} as PNG sequence.")

        import cv2
        for i, frame in enumerate(frames):
            file_path = out_path / f"frame_{i:05d}.png"
            # Ensure frame has 4 channels (BGRA)
            if frame.shape[2] == 3:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2BGRA)
            cv2.imwrite(str(file_path), frame)

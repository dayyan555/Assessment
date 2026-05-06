"""
Option 2: PaddleOCR Detection + TrOCR Recognition

Research shows PaddleOCR achieves 16.27% CER on children's handwriting
vs EasyOCR's 33.33% CER. Combined with TrOCR for recognition.
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional, Any
from PIL import Image
import torch

from transformers import TrOCRProcessor, VisionEncoderDecoderModel

try:
    from paddleocr import PaddleOCR
    PADDLE_AVAILABLE = True
except ImportError:
    PADDLE_AVAILABLE = False
    print("Warning: PaddleOCR not available. Install with: pip install paddleocr")


class PaddleTrOCRReader:
    """Hybrid reader using PaddleOCR for detection and TrOCR for recognition"""

    def __init__(self, model_name: str = "microsoft/trocr-large-handwritten", use_gpu: bool = None):
        """
        Initialize Paddle + TrOCR hybrid reader.

        Args:
            model_name: HuggingFace TrOCR model name
            use_gpu: Whether to use GPU
        """
        print(f"Loading TrOCR model: {model_name}...")
        self.processor = TrOCRProcessor.from_pretrained(model_name)
        self.model = VisionEncoderDecoderModel.from_pretrained(model_name)

        # Setup device
        if use_gpu is None:
            use_gpu = torch.cuda.is_available()

        self.device = "cuda" if use_gpu else "cpu"
        self.model.to(self.device)
        print(f"TrOCR loaded on {self.device}")

        # Initialize PaddleOCR for detection
        if PADDLE_AVAILABLE:
            print("Initializing PaddleOCR detector...")
            self.detector = PaddleOCR(
                use_angle_cls=True,  # Enable angle classification
                lang='en',
                use_gpu=use_gpu,
                show_log=False,
                det=True,  # Enable detection
                rec=False,  # Disable PaddleOCR recognition (we use TrOCR)
            )
            print("PaddleOCR detector initialized")
        else:
            self.detector = None
            print("Warning: PaddleOCR not available")

    def recognize_text(self, image_pil: Image.Image) -> Tuple[str, float]:
        """Recognize text with TrOCR"""
        pixel_values = self.processor(image_pil, return_tensors="pt").pixel_values
        pixel_values = pixel_values.to(self.device)

        with torch.no_grad():
            generated_ids = self.model.generate(
                pixel_values,
                max_new_tokens=100,
                output_scores=True,
                return_dict_in_generate=True
            )

        generated_text = self.processor.batch_decode(generated_ids.sequences, skip_special_tokens=True)[0]

        # Calculate confidence
        if hasattr(generated_ids, 'scores') and len(generated_ids.scores) > 0:
            token_probs = []
            for score in generated_ids.scores:
                probs = torch.softmax(score, dim=-1)
                max_prob = probs.max().item()
                token_probs.append(max_prob)
            confidence = sum(token_probs) / len(token_probs) if token_probs else 0.5
        else:
            confidence = 0.8

        return generated_text, confidence

    def _merge_boxes_into_lines(self, boxes: List, image_height: int) -> List[Tuple[int, int, int, int]]:
        """Merge detection boxes into line-level boxes"""
        if not boxes:
            return []

        # Convert boxes to (x1, y1, x2, y2, y_center)
        simple_boxes = []
        for box in boxes:
            # PaddleOCR returns boxes as [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
            xs = [int(p[0]) for p in box]
            ys = [int(p[1]) for p in box]
            x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
            y_center = (y1 + y2) / 2
            simple_boxes.append((x1, y1, x2, y2, y_center))

        # Sort by y_center
        simple_boxes.sort(key=lambda b: b[4])

        # Group into lines
        line_threshold = max(20, image_height * 0.02)
        lines = []
        current_line = [simple_boxes[0]]

        for box in simple_boxes[1:]:
            if abs(box[4] - current_line[-1][4]) < line_threshold:
                current_line.append(box)
            else:
                lines.append(current_line)
                current_line = [box]

        if current_line:
            lines.append(current_line)

        # Merge boxes in each line
        merged_lines = []
        for line in lines:
            x1 = min(b[0] for b in line)
            y1 = min(b[1] for b in line)
            x2 = max(b[2] for b in line)
            y2 = max(b[3] for b in line)
            merged_lines.append((x1, y1, x2, y2))

        return merged_lines

    def readtext(self, image: np.ndarray) -> List[Tuple[List[List[int]], str, float]]:
        """
        Detect with PaddleOCR and recognize with TrOCR.

        Args:
            image: OpenCV image (BGR or grayscale)

        Returns:
            List of (bbox, text, confidence) tuples
        """
        results = []

        # Convert to RGB
        if len(image.shape) == 2:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        else:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.detector is not None:
            try:
                print("Detecting text regions with PaddleOCR...")
                # PaddleOCR detection
                paddle_result = self.detector.ocr(image_rgb, det=True, rec=False, cls=False)

                if not paddle_result or not paddle_result[0]:
                    print("Warning: No text regions detected")
                    return []

                # Extract boxes - paddle_result[0] is already list of boxes
                # Each box is [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
                boxes = paddle_result[0]

                print(f"Found {len(boxes)} regions")

                # Merge into lines
                h, w = image_rgb.shape[:2]
                line_boxes = self._merge_boxes_into_lines(boxes, h)
                print(f"Merged into {len(line_boxes)} line regions")

                # Recognize each line with TrOCR
                for x1, y1, x2, y2 in line_boxes:
                    # Ensure valid
                    if x2 <= x1 or y2 <= y1:
                        continue

                    # Bounds check
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(w, x2), min(h, y2)

                    # Skip tiny
                    if (x2 - x1) < 20 or (y2 - y1) < 10:
                        continue

                    # Crop and recognize
                    cropped = image_rgb[y1:y2, x1:x2]
                    cropped_pil = Image.fromarray(cropped)
                    text, confidence = self.recognize_text(cropped_pil)

                    if text.strip():
                        bbox_formatted = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
                        results.append((bbox_formatted, text.strip(), confidence))

                print(f"TrOCR recognized {len(results)} lines")

            except Exception as e:
                print(f"Error in PaddleOCR detection: {e}")
                import traceback
                traceback.print_exc()

        return results


def create_reader(gpu: bool = False, model_name: str = "microsoft/trocr-large-handwritten"):
    """Create PaddleOCR + TrOCR hybrid reader"""
    return PaddleTrOCRReader(model_name=model_name, use_gpu=gpu)

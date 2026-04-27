import os

import cv2
import mediapipe as mp
import numpy as np

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class FaceAnalyzer:
    """Face landmark based, rule-based facial feature analyzer.

    Notes:
    - The categories are heuristic, not medical or biometric identification.
    - Thresholds are intentionally softer than the first version so results do not
      collapse into only one or two classes.
    - Most thresholds are based on ratios or angles instead of raw pixels, making
      the output more stable across image sizes.
    """

    def __init__(self, model_path="face_landmarker.task"):
        # Use a path relative to this file so Streamlit Cloud can reliably find
        # the model even if the current working directory changes.
        if not os.path.isabs(model_path):
            model_path = os.path.join(os.path.dirname(__file__), model_path)

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"找不到 MediaPipe 模型檔：{model_path}。請確認 face_landmarker.task 已放在專案根目錄。"
            )

        base_options = python.BaseOptions(model_asset_path=model_path)

        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )

        self.detector = vision.FaceLandmarker.create_from_options(options)

    def analyze_image(self, image_path):
        image = mp.Image.create_from_file(image_path)
        result = self.detector.detect(image)

        if not result.face_landmarks:
            return None

        landmarks = result.face_landmarks[0]

        points = []
        for lm in landmarks:
            points.append({"x": lm.x, "y": lm.y, "z": lm.z})

        return {
            "landmarks": points,
            "blendshapes": result.face_blendshapes,
            "matrixes": result.facial_transformation_matrixes,
        }

    def calculate_distance(self, p1, p2, width, height):
        x1, y1 = p1.x * width, p1.y * height
        x2, y2 = p2.x * width, p2.y * height
        return np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)

    def get_point(self, landmarks, idx, width, height):
        return np.array([landmarks[idx].x * width, landmarks[idx].y * height])

    @staticmethod
    def safe_divide(numerator, denominator, default=0.0):
        if denominator is None or abs(denominator) < 1e-6:
            return default
        return numerator / denominator

    @staticmethod
    def line_angle_degrees(p1, p2):
        """Angle from p1 to p2 in image coordinates, degrees."""
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        return np.degrees(np.arctan2(dy, dx))

    def analyze(self, image):
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        results = self.detector.detect(mp_image)

        if not results.face_landmarks:
            return None, image

        landmarks = results.face_landmarks[0]
        h, w, _ = image.shape

        # --- Landmark selection ---
        # Face
        top = self.get_point(landmarks, 10, w, h)
        bottom = self.get_point(landmarks, 152, w, h)
        left = self.get_point(landmarks, 234, w, h)
        right = self.get_point(landmarks, 454, w, h)
        jaw_left = self.get_point(landmarks, 132, w, h)
        jaw_right = self.get_point(landmarks, 361, w, h)
        forehead_left = self.get_point(landmarks, 71, w, h)
        forehead_right = self.get_point(landmarks, 301, w, h)
        cheekbone_left = self.get_point(landmarks, 50, w, h)
        cheekbone_right = self.get_point(landmarks, 280, w, h)

        # Eyes
        left_eye_inner = self.get_point(landmarks, 133, w, h)
        left_eye_outer = self.get_point(landmarks, 33, w, h)
        left_eye_top = self.get_point(landmarks, 159, w, h)
        left_eye_bottom = self.get_point(landmarks, 145, w, h)

        right_eye_inner = self.get_point(landmarks, 362, w, h)
        right_eye_outer = self.get_point(landmarks, 263, w, h)
        right_eye_top = self.get_point(landmarks, 386, w, h)
        right_eye_bottom = self.get_point(landmarks, 374, w, h)

        # Eyebrows
        left_brow_inner = self.get_point(landmarks, 46, w, h)
        left_brow_peak = self.get_point(landmarks, 105, w, h)
        left_brow_outer = self.get_point(landmarks, 107, w, h)

        right_brow_inner = self.get_point(landmarks, 276, w, h)
        right_brow_peak = self.get_point(landmarks, 334, w, h)
        right_brow_outer = self.get_point(landmarks, 336, w, h)

        # Nose
        nose_bridge = self.get_point(landmarks, 168, w, h)
        nose_tip = self.get_point(landmarks, 1, w, h)
        nose_left = self.get_point(landmarks, 129, w, h)
        nose_right = self.get_point(landmarks, 358, w, h)

        # Lips
        mouth_left = self.get_point(landmarks, 61, w, h)
        mouth_right = self.get_point(landmarks, 291, w, h)
        upper_lip_top = self.get_point(landmarks, 0, w, h)
        upper_lip_bottom = self.get_point(landmarks, 13, w, h)
        lower_lip_top = self.get_point(landmarks, 14, w, h)
        lower_lip_bottom = self.get_point(landmarks, 17, w, h)

        # --- Measurements ---
        analysis = {}

        face_height = np.linalg.norm(bottom - top)
        face_width = np.linalg.norm(right - left)
        jaw_width = np.linalg.norm(jaw_right - jaw_left)
        forehead_width = np.linalg.norm(forehead_right - forehead_left)
        cheekbone_width = np.linalg.norm(cheekbone_right - cheekbone_left)

        ratio_hw = self.safe_divide(face_height, face_width)
        ratio_jc = self.safe_divide(jaw_width, cheekbone_width)
        ratio_fc = self.safe_divide(forehead_width, cheekbone_width)

        # 1. Face shape
        # Softer multi-index logic: height/width + jaw/cheekbone + forehead/cheekbone.
        if ratio_hw >= 1.58:
            analysis["face_shape"] = "長臉 (Long)"
        elif ratio_fc >= 1.04 and ratio_jc <= 0.88:
            analysis["face_shape"] = "心形臉 (Heart)"
        elif ratio_hw <= 1.32 and ratio_jc >= 0.93:
            analysis["face_shape"] = "方臉 (Square)"
        elif ratio_hw <= 1.34 and ratio_jc < 0.93:
            analysis["face_shape"] = "圓臉 (Round)"
        else:
            analysis["face_shape"] = "橢圓臉 (Oval)"

        # 2. Eye shape
        left_eye_width = np.linalg.norm(left_eye_outer - left_eye_inner)
        left_eye_height = np.linalg.norm(left_eye_bottom - left_eye_top)
        right_eye_width = np.linalg.norm(right_eye_outer - right_eye_inner)
        right_eye_height = np.linalg.norm(right_eye_bottom - right_eye_top)

        left_eye_ratio = self.safe_divide(left_eye_width, left_eye_height)
        right_eye_ratio = self.safe_divide(right_eye_width, right_eye_height)
        eye_ratio = (left_eye_ratio + right_eye_ratio) / 2

        # Use angles rather than pixels. Positive means outer corners tend to be higher.
        left_angle = self.line_angle_degrees(left_eye_inner, left_eye_outer)
        right_angle = self.line_angle_degrees(right_eye_outer, right_eye_inner)
        avg_eye_angle = (left_angle + right_angle) / 2

        if avg_eye_angle >= 7:
            analysis["eye_shape"] = "上揚眼 (Upturned)"
        elif avg_eye_angle <= -7:
            analysis["eye_shape"] = "下垂眼 (Downturned)"
        elif eye_ratio <= 2.15:
            analysis["eye_shape"] = "圓眼 (Round)"
        elif eye_ratio >= 3.05:
            analysis["eye_shape"] = "細長眼 (Slender)"
        else:
            analysis["eye_shape"] = "杏仁眼 (Almond)"

        # 3. Eyebrow shape
        left_brow_width = np.linalg.norm(left_brow_outer - left_brow_inner)
        right_brow_width = np.linalg.norm(right_brow_outer - right_brow_inner)
        avg_brow_width = (left_brow_width + right_brow_width) / 2

        left_arch_ratio = self.safe_divide(abs(left_brow_peak[1] - left_brow_inner[1]), left_brow_width)
        right_arch_ratio = self.safe_divide(abs(right_brow_peak[1] - right_brow_inner[1]), right_brow_width)
        avg_arch_ratio = (left_arch_ratio + right_arch_ratio) / 2

        left_brow_angle = self.line_angle_degrees(left_brow_inner, left_brow_outer)
        right_brow_angle = self.line_angle_degrees(right_brow_outer, right_brow_inner)
        avg_brow_angle = (left_brow_angle + right_brow_angle) / 2

        if avg_arch_ratio >= 0.22:
            analysis["eyebrow_shape"] = "拱眉 (Arched)"
        elif avg_brow_angle <= -7:
            analysis["eyebrow_shape"] = "上揚眉 (Upturned)"
        elif avg_brow_angle >= 7:
            analysis["eyebrow_shape"] = "下垂眉 (Downturned)"
        else:
            analysis["eyebrow_shape"] = "平眉 (Straight)"

        # 4. Nose shape
        nose_width = np.linalg.norm(nose_right - nose_left)
        nose_length = np.linalg.norm(nose_tip - nose_bridge)
        nose_face_ratio = self.safe_divide(nose_width, face_width)
        nose_length_ratio = self.safe_divide(nose_length, face_height)
        inter_eye_dist = np.linalg.norm(right_eye_inner - left_eye_inner)

        # Width first, then length. This avoids most noses being forced into one bridge category.
        if nose_face_ratio >= 0.31:
            analysis["nose_shape"] = "寬鼻 (Wide)"
        elif nose_face_ratio <= 0.22:
            analysis["nose_shape"] = "窄鼻 (Narrow)"
        elif nose_length_ratio >= 0.36:
            analysis["nose_shape"] = "高鼻樑 (High bridge)"
        elif nose_length_ratio <= 0.27:
            analysis["nose_shape"] = "低鼻樑 (Low bridge)"
        else:
            analysis["nose_shape"] = "中等鼻 (Medium)"

        # 5. Lips
        upper_lip = np.linalg.norm(upper_lip_bottom - upper_lip_top)
        lower_lip = np.linalg.norm(lower_lip_bottom - lower_lip_top)
        total_lip = upper_lip + lower_lip
        mouth_width = np.linalg.norm(mouth_right - mouth_left)
        lip_face_ratio = self.safe_divide(total_lip, face_height)
        upper_lip_share = self.safe_divide(upper_lip, total_lip, default=0.5)

        if upper_lip_share >= 0.57:
            analysis["lips"] = "上唇較厚 (Thicker upper lip)"
        elif upper_lip_share <= 0.38:
            analysis["lips"] = "下唇較厚 (Thicker lower lip)"
        elif lip_face_ratio >= 0.13:
            analysis["lips"] = "厚唇 (Thick)"
        elif lip_face_ratio <= 0.075:
            analysis["lips"] = "薄唇 (Thin)"
        else:
            analysis["lips"] = "中等唇 (Medium)"

        # 6. Ratios shown in the Streamlit app
        avg_eye_width = (left_eye_width + right_eye_width) / 2
        analysis["eye_width_eye_dist_ratio"] = round(self.safe_divide(avg_eye_width, inter_eye_dist), 3)
        analysis["nose_eye_ratio"] = round(self.safe_divide(nose_width, inter_eye_dist), 3)
        analysis["mouth_eye_ratio"] = round(self.safe_divide(mouth_width, inter_eye_dist), 3)

        # Extra diagnostic ratios for future tuning. The current app will not break if it ignores them.
        analysis["debug_ratios"] = {
            "face_height_width_ratio": round(ratio_hw, 3),
            "jaw_cheekbone_ratio": round(ratio_jc, 3),
            "forehead_cheekbone_ratio": round(ratio_fc, 3),
            "eye_width_height_ratio": round(eye_ratio, 3),
            "eye_angle_degree": round(avg_eye_angle, 2),
            "brow_arch_ratio": round(avg_arch_ratio, 3),
            "brow_angle_degree": round(avg_brow_angle, 2),
            "nose_face_width_ratio": round(nose_face_ratio, 3),
            "nose_face_length_ratio": round(nose_length_ratio, 3),
            "lip_face_height_ratio": round(lip_face_ratio, 3),
            "upper_lip_share": round(upper_lip_share, 3),
        }

        # --- Draw annotations ---
        annotated_image = image.copy()

        def draw_pts(pts, color, closed=False):
            pts = np.array(pts, np.int32).reshape((-1, 1, 2))
            cv2.polylines(annotated_image, [pts], closed, color, 2)

        draw_pts([top, left, bottom, right], (0, 255, 0), True)
        draw_pts([left_eye_inner, left_eye_top, left_eye_outer, left_eye_bottom], (255, 0, 0), True)
        draw_pts([right_eye_inner, right_eye_top, right_eye_outer, right_eye_bottom], (255, 0, 0), True)
        draw_pts([left_brow_inner, left_brow_peak, left_brow_outer], (0, 0, 255))
        draw_pts([right_brow_inner, right_brow_peak, right_brow_outer], (0, 0, 255))
        draw_pts([nose_bridge, nose_tip, nose_left, nose_right, nose_tip], (0, 255, 255))
        draw_pts([mouth_left, upper_lip_top, mouth_right, lower_lip_bottom], (255, 0, 255), True)

        return analysis, annotated_image

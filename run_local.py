"""
Geometric Drawing Completion System
Two Modes:
  1) Smart Matching - Feature matching + template matching (no neural network)
  2) PConv + Matching - Neural network guided by matched original

Run: python run_local.py
Requirements: pip install torch torchvision opencv-python numpy Pillow matplotlib scikit-image
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as transforms
import numpy as np
import cv2
from PIL import Image
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
# اجعل matplotlib يستخدم خطاً يدعم العربي (متوفر على ويندوز)
try:
    plt.rcParams['font.family'] = ['Segoe UI', 'Tahoma', 'Arial', 'DejaVu Sans']
except Exception:
    pass
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import tkinter as tk
from tkinter import filedialog, messagebox
import os
import glob

# واجهة أنيقة عصرية - customtkinter
try:
    import customtkinter as ctk
    ctk.set_appearance_mode("light")
    ctk.set_default_color_theme("blue")
    HAS_CTK = True
except ImportError:
    HAS_CTK = False
    print("=" * 55)
    print("للحصول على الواجهة الأنيقة، نصّب المكتبة:")
    print("   pip install customtkinter")
    print("سيتم استخدام الواجهة العادية مؤقتاً.")
    print("=" * 55)

# دعم العربية الصحيحة (إصلاح الحروف المقلوبة والمنفصلة)
try:
    import arabic_reshaper
    from bidi.algorithm import get_display
    HAS_ARABIC = True
except ImportError:
    HAS_ARABIC = False
    print("=" * 55)
    print("لعرض العربية بشكل صحيح، نصّب المكتبتين:")
    print("   pip install arabic-reshaper python-bidi")
    print("=" * 55)


def ar(text):
    """
    يعالج النص العربي ليظهر بشكل صحيح (موصول ومن اليمين لليسار).
    إذا لم تكن المكتبات منصّبة، يرجع النص كما هو.
    يتعامل مع النصوص المختلطة (عربي + إنجليزي + أرقام).
    """
    if not HAS_ARABIC or not text:
        return text
    try:
        reshaped = arabic_reshaper.reshape(text)
        return get_display(reshaped)
    except Exception:
        return text


IMAGE_SIZE = 256
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


# ==================== PConv Model ====================
class PartialConv2d(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, stride=1, padding=0, bias=True):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding, bias=bias)
        self.mask_conv = nn.Conv2d(1, 1, kernel_size, stride, padding, bias=False)
        nn.init.constant_(self.mask_conv.weight, 1.0)
        for p in self.mask_conv.parameters(): p.requires_grad = False
        self.ks = kernel_size
    def forward(self, x, mask):
        output = self.conv(x * mask)
        with torch.no_grad():
            ms = self.mask_conv(mask)
            ratio = (self.ks*self.ks) / (ms + 1e-8) * (ms > 0).float()
        return output * ratio, (ms > 0).float()

class PConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1):
        super().__init__()
        self.pconv = PartialConv2d(in_ch, out_ch, kernel_size, stride, padding=kernel_size//2)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
    def forward(self, x, mask):
        x, mask = self.pconv(x, mask)
        return self.relu(self.bn(x)), mask

class PConvUNet(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, feat=[64, 128, 256, 512]):
        super().__init__()
        self.enc1_1=PConvBlock(in_ch,feat[0],3,1); self.enc1_2=PConvBlock(feat[0],feat[0],3,1)
        self.enc2_1=PConvBlock(feat[0],feat[1],3,2); self.enc2_2=PConvBlock(feat[1],feat[1],3,1)
        self.enc3_1=PConvBlock(feat[1],feat[2],3,2); self.enc3_2=PConvBlock(feat[2],feat[2],3,1)
        self.enc4_1=PConvBlock(feat[2],feat[3],3,2); self.enc4_2=PConvBlock(feat[3],feat[3],3,1)
        self.dec3_1=PConvBlock(feat[3]+feat[2],feat[2],3,1); self.dec3_2=PConvBlock(feat[2],feat[2],3,1)
        self.dec2_1=PConvBlock(feat[2]+feat[1],feat[1],3,1); self.dec2_2=PConvBlock(feat[1],feat[1],3,1)
        self.dec1_1=PConvBlock(feat[1]+feat[0],feat[0],3,1); self.dec1_2=PConvBlock(feat[0],feat[0],3,1)
        self.final=nn.Sequential(nn.Conv2d(feat[0],feat[0]//2,3,padding=1),nn.ReLU(True),nn.Conv2d(feat[0]//2,out_ch,1),nn.Sigmoid())
        self.dropout=nn.Dropout2d(0.3)
    def forward(self, masked_image, mask):
        e1,m1=self.enc1_1(masked_image,mask); e1,m1=self.enc1_2(e1,m1)
        e2,m2=self.enc2_1(e1,m1); e2,m2=self.enc2_2(e2,m2)
        e3,m3=self.enc3_1(e2,m2); e3,m3=self.enc3_2(e3,m3)
        e4,m4=self.enc4_1(e3,m3); e4,m4=self.enc4_2(e4,m4); e4=self.dropout(e4)
        d3=torch.cat([F.interpolate(e4,size=e3.shape[2:],mode='bilinear',align_corners=True),e3],1)
        d3,md3=self.dec3_1(d3,torch.max(F.interpolate(m4,size=m3.shape[2:],mode='nearest'),m3)); d3,md3=self.dec3_2(d3,md3)
        d2=torch.cat([F.interpolate(d3,size=e2.shape[2:],mode='bilinear',align_corners=True),e2],1)
        d2,md2=self.dec2_1(d2,torch.max(F.interpolate(md3,size=m2.shape[2:],mode='nearest'),m2)); d2,md2=self.dec2_2(d2,md2)
        d1=torch.cat([F.interpolate(d2,size=e1.shape[2:],mode='bilinear',align_corners=True),e1],1)
        d1,md1=self.dec1_1(d1,torch.max(F.interpolate(md2,size=m1.shape[2:],mode='nearest'),m1)); d1,md1=self.dec1_2(d1,md1)
        return self.final(d1)


# ==================== Image Processing ====================
def resize_and_pad(img, size=256):
    w, h = img.size
    ratio = min(size/w, size/h)
    nw, nh = int(w*ratio), int(h*ratio)
    r = Image.new('L', (size,size), 255)
    r.paste(img.resize((nw,nh), Image.LANCZOS), ((size-nw)//2, (size-nh)//2))
    # نعيد معلومات التحجيم لتحويل البكسل لاحقاً
    return r, ratio, (w, h)

def load_and_process(path, size=256, return_scale=False):
    """
    Load image and extract the drawing structure regardless of colors/background.
    If return_scale=True, also returns (ratio, original_size) for px->cm conversion.
    """
    # Step 1: Load and convert to grayscale
    img = Image.open(path).convert('L')

    # Step 2: Resize and pad
    img, ratio, orig_size = resize_and_pad(img, size)
    img_array = np.array(img)

    # Step 3: Detect if background is dark (inverted drawing)
    # If the mean is dark, the drawing is white on dark background -> invert it
    mean_val = np.mean(img_array)
    if mean_val < 127:
        img_array = 255 - img_array

    # Step 4: Denoise (remove texture noise from paper, scan artifacts, etc.)
    denoised = cv2.fastNlMeansDenoising(img_array, h=15)

    # Step 5: Normalize brightness (handles dim/bright scans)
    # Stretch intensity range to use full 0-255
    min_val, max_val = np.min(denoised), np.max(denoised)
    if max_val > min_val:
        normalized = ((denoised - min_val) * 255.0 / (max_val - min_val)).astype(np.uint8)
    else:
        normalized = denoised

    # Step 6: Enhance contrast with CLAHE (makes faint lines visible)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(normalized)

    # Step 7: Extract lines using Otsu's automatic thresholding
    # Otsu automatically finds the best threshold - works with any background
    _, binary_otsu = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Step 8: Combine with adaptive threshold (catches faint details)
    binary_adaptive = cv2.adaptiveThreshold(
        enhanced, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=15, C=10
    )

    # Combine: a pixel is "line" if EITHER method says it's a line
    # (OR logic: pixel is black if black in either result)
    binary = cv2.bitwise_and(binary_otsu, binary_adaptive)

    # Step 9: Clean tiny noise
    kernel = np.ones((2, 2), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)

    if return_scale:
        return binary, ratio, orig_size
    return binary


# ==================== Smart Matching Algorithms ====================
def compute_ssim(img1, img2):
    """SSIM - Structural Similarity Index"""
    C1 = (0.01 * 255)**2
    C2 = (0.03 * 255)**2
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    mu1 = cv2.GaussianBlur(img1, (11,11), 1.5)
    mu2 = cv2.GaussianBlur(img2, (11,11), 1.5)
    mu1_sq, mu2_sq, mu1_mu2 = mu1**2, mu2**2, mu1*mu2
    sigma1_sq = cv2.GaussianBlur(img1**2, (11,11), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(img2**2, (11,11), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(img1*img2, (11,11), 1.5) - mu1_mu2
    ssim = ((2*mu1_mu2+C1)*(2*sigma12+C2)) / ((mu1_sq+mu2_sq+C1)*(sigma1_sq+sigma2_sq+C2))
    return ssim.mean()

def compute_orb_score(img1, img2):
    """ORB Feature Matching Score"""
    orb = cv2.ORB_create(nfeatures=500)
    kp1, des1 = orb.detectAndCompute(img1, None)
    kp2, des2 = orb.detectAndCompute(img2, None)
    if des1 is None or des2 is None or len(des1) < 2 or len(des2) < 2:
        return 0.0
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    matches = bf.knnMatch(des1, des2, k=2)
    good = []
    for m_list in matches:
        if len(m_list) == 2:
            m, n = m_list
            if m.distance < 0.75 * n.distance:
                good.append(m)
    return len(good) / max(len(kp1), 1)

def compute_histogram_score(img1, img2):
    """Histogram Comparison"""
    hist1 = cv2.calcHist([img1], [0], None, [256], [0,256])
    hist2 = cv2.calcHist([img2], [0], None, [256], [0,256])
    cv2.normalize(hist1, hist1); cv2.normalize(hist2, hist2)
    return cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)

def compute_edge_similarity(img1, img2):
    """Edge-based Similarity using Canny"""
    edges1 = cv2.Canny(img1, 50, 150)
    edges2 = cv2.Canny(img2, 50, 150)
    # Intersection over Union of edges
    intersection = np.logical_and(edges1 > 0, edges2 > 0).sum()
    union = np.logical_or(edges1 > 0, edges2 > 0).sum()
    if union == 0: return 0.0
    return intersection / union


# ==================== Deep Learning Feature Extractor (AI) ====================
class DeepFeatureExtractor:
    """
    ResNet50 pretrained on ImageNet - extracts deep semantic features
    Returns a 2048-dim feature vector per image
    This is AI-powered: uses neural network to understand image content
    """
    _instance = None

    def __new__(cls):
        # Singleton - load model only once
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        print("Loading ResNet50 AI model...")
        # Load pretrained ResNet50 from torchvision
        resnet = models.resnet50(weights='IMAGENET1K_V2')
        # Remove final classification layer - keep only feature extractor
        self.model = nn.Sequential(*list(resnet.children())[:-1]).to(DEVICE)
        self.model.eval()

        # ImageNet standard preprocessing
        self.transform = transforms.Compose([
            transforms.Resize(224),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])
        self._initialized = True
        print("ResNet50 loaded successfully!")

    @torch.no_grad()
    def extract(self, img_gray):
        """Extract 2048-dim AI features from grayscale image"""
        # Convert grayscale to RGB (ResNet needs 3 channels)
        img_rgb = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2RGB)
        img_pil = Image.fromarray(img_rgb)
        img_tensor = self.transform(img_pil).unsqueeze(0).to(DEVICE)
        features = self.model(img_tensor)
        features = features.squeeze().cpu().numpy()  # (2048,)
        # L2 normalize for cosine similarity
        features = features / (np.linalg.norm(features) + 1e-8)
        return features


def compute_deep_similarity(feat1, feat2):
    """Cosine similarity between two feature vectors (AI-based)"""
    return float(np.dot(feat1, feat2))


def find_best_match(incomplete_img, database_paths, deep_extractor=None):
    """
    Find the best matching original image using 5 algorithms:
    - Deep Features (ResNet50 AI) - most powerful
    - SSIM - structural similarity
    - ORB - keypoint matching
    - Edge - edge-based IoU
    - Histogram - intensity distribution
    Returns: list of scores sorted by combined score (descending)
    """
    scores = []

    # Extract AI features from input image (once)
    input_features = None
    if deep_extractor is not None:
        input_features = deep_extractor.extract(incomplete_img)

    for path in database_paths:
        original = load_and_process(path, IMAGE_SIZE)

        # Traditional algorithms
        ssim = compute_ssim(incomplete_img, original)
        orb = compute_orb_score(incomplete_img, original)
        hist = compute_histogram_score(incomplete_img, original)
        edge = compute_edge_similarity(incomplete_img, original)

        # AI-based deep features
        deep = 0.0
        if deep_extractor is not None:
            orig_features = deep_extractor.extract(original)
            deep = compute_deep_similarity(input_features, orig_features)

        # Weighted combination - AI gets highest weight
        if deep_extractor is not None:
            combined = 0.40*deep + 0.25*ssim + 0.15*orb + 0.15*edge + 0.05*hist
        else:
            combined = 0.35*ssim + 0.25*orb + 0.25*edge + 0.15*hist

        scores.append({
            'path': path,
            'combined': combined,
            'deep': deep,
            'ssim': ssim,
            'orb': orb,
            'hist': hist,
            'edge': edge,
            'image': original
        })

    scores.sort(key=lambda x: x['combined'], reverse=True)
    return scores


def detect_missing_from_incomplete(incomplete_img):
    """
    Detect missing regions from the incomplete image itself.
    Missing regions = large WHITE gaps inside the drawing shape
    """
    # Step 1: Find where lines exist (content)
    binary = (incomplete_img < 180).astype(np.uint8)

    coords = np.where(binary > 0)
    if len(coords[0]) == 0:
        return np.ones_like(incomplete_img, dtype=np.float32)

    # Step 2: Create the drawing "envelope" - the general shape of the drawing
    # Dilate lines heavily to fill the interior of the drawing
    kernel_big = np.ones((15, 15), np.uint8)
    drawing_envelope = cv2.dilate(binary, kernel_big, iterations=3)
    # Close small gaps to form solid drawing area
    drawing_envelope = cv2.morphologyEx(drawing_envelope, cv2.MORPH_CLOSE,
                                         np.ones((25, 25), np.uint8), iterations=2)

    # Step 3: Find the INTERIOR of drawing (where drawing exists but after shrinking)
    # We need regions inside the drawing boundary
    # Erode the envelope to get "inside" area
    inside_drawing = cv2.erode(drawing_envelope, np.ones((5, 5), np.uint8), iterations=1)

    # Step 4: Missing = (inside drawing) AND (no line there) - i.e. white gaps inside
    white_pixels = (incomplete_img > 220).astype(np.uint8)
    missing_raw = inside_drawing & white_pixels

    # Step 5: Keep only LARGE connected missing regions (real erased areas)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(missing_raw, connectivity=8)

    missing_clean = np.zeros_like(missing_raw)
    # Get total drawing area for relative size threshold
    total_area = np.sum(drawing_envelope)

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        # Region must be: big enough to be real erased area, but not huge (that would be background)
        if 100 < area < total_area * 0.3:
            missing_clean[labels == i] = 1

    # Step 6: Slight dilation to include line edges
    kernel = np.ones((3, 3), np.uint8)
    missing_region = cv2.dilate(missing_clean, kernel, iterations=1)

    # Mask: 1=known, 0=missing
    mask = 1.0 - missing_region.astype(np.float32)
    return mask


def align_to_reference(incomplete, original):
    """
    محاذاة قوية: تجرّب إزاحات متعددة وتختار الأفضل (أعلى تطابق بين الخطوط).
    يعالج الإزاحات حتى ±15 بكسل بدقة، مما يمنع اعتبار الخطوط المزاحة كأخطاء.
    """
    try:
        inc_bin = (incomplete < 210).astype(np.uint8)
        orig_bin = (original < 210).astype(np.uint8)

        best_shift = (0, 0)
        best_score = -1

        # المرحلة 1: بحث خشن (كل 3 بكسل) في نطاق ±15
        for dy in range(-15, 16, 3):
            for dx in range(-15, 16, 3):
                M = np.float32([[1, 0, dx], [0, 1, dy]])
                shifted = cv2.warpAffine(inc_bin, M, (inc_bin.shape[1], inc_bin.shape[0]), borderValue=0)
                # التطابق = عدد البكسلات المشتركة (overlap)
                overlap = np.sum(shifted & orig_bin)
                if overlap > best_score:
                    best_score = overlap
                    best_shift = (dx, dy)

        # المرحلة 2: بحث دقيق (كل 1 بكسل) حول أفضل نتيجة
        cx, cy = best_shift
        for dy in range(cy-2, cy+3):
            for dx in range(cx-2, cx+3):
                M = np.float32([[1, 0, dx], [0, 1, dy]])
                shifted = cv2.warpAffine(inc_bin, M, (inc_bin.shape[1], inc_bin.shape[0]), borderValue=0)
                overlap = np.sum(shifted & orig_bin)
                if overlap > best_score:
                    best_score = overlap
                    best_shift = (dx, dy)

        # طبّق أفضل إزاحة على الصورة الرمادية الأصلية
        dx, dy = best_shift
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        aligned = cv2.warpAffine(incomplete, M, (incomplete.shape[1], incomplete.shape[0]),
                                  borderValue=255)
        return aligned
    except Exception:
        return incomplete


def detect_missing_mask(incomplete, original):
    """
    Detect missing regions by comparing incomplete with matched original.
    Uses difference image analysis with strong tolerance for misalignment.
    """
    # Blur both to reduce noise from small misalignments
    inc_blur = cv2.GaussianBlur(incomplete, (5, 5), 0)
    orig_blur = cv2.GaussianBlur(original, (5, 5), 0)

    # Areas where original is DARKER than incomplete = potentially missing lines
    # عتبة أعلى (50 بدل 30) لتجاهل الفروقات البسيطة من الإزاحة
    darker_in_orig = (inc_blur.astype(np.int16) - orig_blur.astype(np.int16)) > 50
    darker_in_orig = darker_in_orig.astype(np.uint8)

    # Lines exist in original but not in incomplete
    inc_binary = (incomplete < 210).astype(np.uint8)
    orig_binary = (original < 210).astype(np.uint8)

    # هامش تسامح كبير للإزاحة (نواة 9×9 = تسامح ~4px لكل اتجاه)
    # هذا يمنع اعتبار الخطوط المزاحة قليلاً كأنها ناقصة
    kernel_tol = np.ones((9, 9), np.uint8)
    inc_dilated = cv2.dilate(inc_binary, kernel_tol, iterations=1)
    missing_by_binary = orig_binary & ~inc_dilated

    # دمج الطريقتين - لكن نشترط أن تكون المنطقة مكتشفة بالطريقتين (AND)
    # لتقليل الإيجابيات الكاذبة الناتجة عن الإزاحة
    missing = (darker_in_orig & missing_by_binary).astype(np.uint8)

    # Dilate to cover line thickness
    kernel = np.ones((3, 3), np.uint8)
    missing_region = cv2.dilate(missing, kernel, iterations=2)

    # Closing to connect nearby parts
    kernel_close = np.ones((5, 5), np.uint8)
    missing_region = cv2.morphologyEx(missing_region, cv2.MORPH_CLOSE, kernel_close, iterations=1)

    # Keep only SIGNIFICANT regions (عتبة مساحة أعلى: 40 بدل 5)
    # الخطوط الناقصة الحقيقية كبيرة، الإزاحات الصغيرة تُهمل
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(missing_region, connectivity=8)
    missing_clean = np.zeros_like(missing_region)
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area > 40:
            missing_clean[labels == i] = 1

    mask = 1.0 - missing_clean.astype(np.float32)
    return mask


def analyze_error_geometry(error_region, full_image_shape):
    """
    Smart geometric analysis of an error using AI-like reasoning.
    Provides deep geometric description specific to isometric drawings:
    - Exact angle and isometric-axis classification (30/90/150)
    - Straightness measure
    - Geometric role (axis edge, contour, hidden line, etc.)
    """
    h_total, w_total = full_image_shape
    coords = np.where(error_region > 0)
    if len(coords[0]) == 0:
        return None

    ys, xs = coords[0], coords[1]
    cx, cy = np.mean(xs), np.mean(ys)
    width = xs.max() - xs.min() + 1
    height = ys.max() - ys.min() + 1
    area = len(xs)

    # === 1. TYPE (line, curve, blob) ===
    aspect_ratio = max(width, height) / max(min(width, height), 1)
    fill_ratio = area / (width * height) if width * height > 0 else 0

    # احسب الاستقامة أولاً لتحديد النوع بدقة
    straightness_pre = 0
    if len(xs) > 5:
        _pts = np.column_stack([xs, ys]).astype(np.float64)
        _c = _pts - _pts.mean(axis=0)
        _ev = np.linalg.eigvalsh(np.cov(_c.T))
        _ev = np.sort(_ev)[::-1]
        if _ev[0] > 0:
            straightness_pre = 1.0 - (_ev[1] / (_ev[0] + 1e-8))

    if straightness_pre > 0.9:
        shape_type_ar = "خط مستقيم"; shape_type_en = "straight line"
    elif aspect_ratio < 2 and fill_ratio > 0.5 and straightness_pre < 0.6:
        shape_type_ar = "بقعة"; shape_type_en = "blob"
    elif straightness_pre > 0.55:
        shape_type_ar = "خط منحني"; shape_type_en = "curved line"
    else:
        shape_type_ar = "شكل غير منتظم"; shape_type_en = "irregular shape"

    # === 2. ORIENTATION + exact angle using PCA ===
    angle_deg = 0
    straightness = 0
    if len(xs) > 5:
        points = np.column_stack([xs, ys]).astype(np.float64)
        mean = points.mean(axis=0)
        centered = points - mean
        cov = np.cov(centered.T)
        eigenvalues, eigenvectors = np.linalg.eig(cov)
        order = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[order]
        eigenvectors = eigenvectors[:, order]
        dx, dy = eigenvectors[:, 0]
        angle_rad = np.arctan2(dy, dx)
        angle_deg = np.degrees(angle_rad) % 180  # 0..180 (يميز اتجاه الميل)
        # Straightness: ratio of eigenvalues (how line-like vs spread)
        if eigenvalues[0] > 0:
            straightness = 1.0 - (eigenvalues[1] / (eigenvalues[0] + 1e-8))

        if angle_deg < 15 or angle_deg > 165:
            orientation_ar = "أفقي"; orientation_en = "horizontal"
        elif 75 < angle_deg < 105:
            orientation_ar = "عمودي"; orientation_en = "vertical"
        else:
            orientation_ar = "مائل"; orientation_en = "diagonal"
    else:
        orientation_ar = "غير محدد"; orientation_en = "undefined"

    # === 3. ISOMETRIC AXIS classification ===
    # In isometric drawings the three principal axes are at 30, 90, 150 degrees
    # Determine which isometric axis this line is closest to
    iso_axis_ar = ""
    iso_axis_en = ""
    if shape_type_en in ("straight line", "curved line"):
        candidates = {
            30: ("محور إيزومتري يميني (30°)", "right isometric axis (30°)"),
            90: ("محور شاقولي (90°)", "vertical axis (90°)"),
            150: ("محور إيزومتري يساري (150°)", "left isometric axis (150°)"),
            0: ("خط أفقي", "horizontal line")
        }
        # find closest canonical isometric angle
        best_angle = min(candidates.keys(), key=lambda a: min(abs(angle_deg - a), abs(angle_deg - a + 180), abs(angle_deg - a - 180)))
        iso_axis_ar, iso_axis_en = candidates[best_angle]

    # === 4. SIZE ===
    relative_size = (width * height) / (h_total * w_total)
    if relative_size > 0.05:
        size_ar = "كبير"; size_en = "large"
    elif relative_size > 0.01:
        size_ar = "متوسط"; size_en = "medium"
    else:
        size_ar = "صغير"; size_en = "small"

    # === 5. LOCATION (4x4 grid = 16 zones for higher precision) ===
    # النسبة المئوية الدقيقة للموقع
    px = cx / w_total   # 0..1 من اليسار لليمين
    py = cy / h_total   # 0..1 من الأعلى للأسفل
    pct_x = int(px * 100)
    pct_y = int(py * 100)

    # تقسيم أفقي دقيق (4 مناطق)
    if px < 0.25:
        h_pos_ar = "أقصى اليسار"; h_pos_en = "far-left"
    elif px < 0.5:
        h_pos_ar = "يسار الوسط"; h_pos_en = "center-left"
    elif px < 0.75:
        h_pos_ar = "يمين الوسط"; h_pos_en = "center-right"
    else:
        h_pos_ar = "أقصى اليمين"; h_pos_en = "far-right"

    # تقسيم عمودي دقيق (4 مناطق)
    if py < 0.25:
        v_pos_ar = "الأعلى"; v_pos_en = "top"
    elif py < 0.5:
        v_pos_ar = "أعلى المنتصف"; v_pos_en = "upper-middle"
    elif py < 0.75:
        v_pos_ar = "أسفل المنتصف"; v_pos_en = "lower-middle"
    else:
        v_pos_ar = "الأسفل"; v_pos_en = "bottom"

    # تحديد بسيط (للتوافق مع الكود القديم - 9 مناطق)
    simple_h = "اليسار" if cx < w_total/3 else "الوسط" if cx < 2*w_total/3 else "اليمين"
    simple_v = "الأعلى" if cy < h_total/3 else "الوسط" if cy < 2*h_total/3 else "الأسفل"

    # === رقم المربع في شبكة 4×4 (مرقّمة 1-16) ===
    # الترقيم: الصف الأول 1-2-3-4، الصف الثاني 5-6-7-8 ... إلخ
    col = min(int(px * 4), 3)   # العمود 0..3
    row = min(int(py * 4), 3)   # الصف 0..3
    grid_cell = row * 4 + col + 1   # رقم المربع 1..16

    # === 6. LENGTH ===
    if shape_type_en == "straight line":
        line_length = np.sqrt(width**2 + height**2)
    else:
        line_length = max(width, height)

    # === 7. STRAIGHTNESS description ===
    if straightness > 0.95:
        straight_ar = "مستقيم تماماً"; straight_en = "perfectly straight"
    elif straightness > 0.8:
        straight_ar = "شبه مستقيم"; straight_en = "nearly straight"
    else:
        straight_ar = "غير مستقيم"; straight_en = "irregular"

    # === 8. GEOMETRIC ROLE (position-based reasoning) ===
    near_edge = (cx < w_total*0.15 or cx > w_total*0.85 or cy < h_total*0.15 or cy > h_total*0.85)
    if near_edge:
        role_ar = "حد خارجي للمجسم"; role_en = "outer contour edge"
    elif shape_type_en == "straight line" and size_en in ("large", "medium"):
        role_ar = "ضلع داخلي رئيسي"; role_en = "main internal edge"
    else:
        role_ar = "تفصيل داخلي"; role_en = "internal detail"

    # === 9. Build basic descriptive text ===
    description_ar = (f"{shape_type_ar} {straight_ar} باتجاه {orientation_ar}، "
                      f"بزاوية {int(angle_deg)}° ({iso_axis_ar})، "
                      f"حجمه {size_ar} ويقع في {v_pos_ar}-{h_pos_ar} من الرسمة، "
                      f"بطول تقريبي {int(line_length)} بكسل، ويمثل {role_ar}")

    description_en = (f"{straight_en.capitalize()} {orientation_en} {shape_type_en} "
                      f"at {int(angle_deg)}° ({iso_axis_en}), {size_en} size, "
                      f"located at {v_pos_en}-{h_pos_en}, length ~{int(line_length)}px, "
                      f"represents {role_en}")

    return {
        'shape_type_ar': shape_type_ar, 'shape_type_en': shape_type_en,
        'orientation_ar': orientation_ar, 'orientation_en': orientation_en,
        'iso_axis_ar': iso_axis_ar, 'iso_axis_en': iso_axis_en,
        'straight_ar': straight_ar, 'straight_en': straight_en,
        'role_ar': role_ar, 'role_en': role_en,
        'size_ar': size_ar, 'size_en': size_en,
        'location_ar': f"{simple_v}-{simple_h}",   # 9 مناطق (توافق قديم)
        'location_en': f"{v_pos_en}-{h_pos_en}",
        'precise_loc_ar': f"{v_pos_ar} {h_pos_ar}",  # 16 منطقة دقيقة
        'pct_x': pct_x, 'pct_y': pct_y,              # النسبة المئوية الدقيقة
        'grid_cell': grid_cell,                       # رقم المربع في شبكة 4×4 (1-16)
        'description_ar': description_ar,
        'description_en': description_en,
        'cx': cx, 'cy': cy,
        'width': width, 'height': height,
        'angle_deg': int(angle_deg),
        'straightness': round(float(straightness), 2),
        'length': int(line_length),
        'angle': angle_deg if len(xs) > 5 else 0,
    }


def location_phrase(loc):
    """تحويل الموقع من 'الأعلى-اليمين' إلى عبارة طبيعية مثل 'الزاوية العلوية اليمنى'"""
    mapping = {
        "الأعلى-اليمين": "الزاوية العلوية اليمنى",
        "الأعلى-الوسط": "أعلى الرسمة",
        "الأعلى-اليسار": "الزاوية العلوية اليسرى",
        "الوسط-اليمين": "الجهة اليمنى",
        "الوسط-الوسط": "وسط الرسمة",
        "الوسط-اليسار": "الجهة اليسرى",
        "الأسفل-اليمين": "الزاوية السفلية اليمنى",
        "الأسفل-الوسط": "أسفل الرسمة",
        "الأسفل-اليسار": "الزاوية السفلية اليسرى",
    }
    return mapping.get(loc, loc)


def describe_error_geometric(geo_info, error_type="wrong"):
    """
    الوصف المختصر الأساسي (يُستخدم كأساس للنظام الذكي أدناه).
    """
    if geo_info is None:
        return "خطأ غير محدد."

    place = geo_info.get('precise_loc_ar', location_phrase(geo_info.get('location_ar', '')))
    grid_cell = geo_info.get('grid_cell', None)
    iso = geo_info.get('iso_axis_ar', '')
    length_diff = geo_info.get('length_diff', 0)

    if grid_cell is not None:
        place_simple = f"المربع رقم {grid_cell}"
    else:
        place_simple = f"منطقة {place}"

    axis_hint = ""
    if iso and "إيزومتري" in iso:
        axis_hint = f" على {iso}"
    elif iso == "محور شاقولي (90°)":
        axis_hint = " بشكل عمودي"
    elif iso == "خط أفقي":
        axis_hint = " بشكل أفقي"

    if error_type == "wrong":
        return f"يوجد خط زائد{axis_hint} في {place_simple}."
    elif error_type == "missing":
        return f"يوجد خط ناقص{axis_hint} في {place_simple}."
    elif error_type == "longer":
        cm = geo_info.get('length_diff_cm', None)
        amount = f"{cm} سم" if cm is not None else f"{abs(length_diff)} بكسل"
        return f"يوجد خط أطول من اللازم في {place_simple} بزيادة حوالي {amount}."
    elif error_type == "shorter":
        cm = geo_info.get('length_diff_cm', None)
        amount = f"{cm} سم" if cm is not None else f"{abs(length_diff)} بكسل"
        return f"يوجد خط أقصر من اللازم في {place_simple} بنقصان حوالي {amount}."
    else:
        return f"يوجد خطأ في منطقة {place}."


# ============================================================================
#  المحلل الوصفي الذكي — نظام خبير لتوليد اللغة الطبيعية
#  (Expert System + Natural Language Generation - NLG)
#
#  نظام ذكاء اصطناعي كلاسيكي مبني خصيصاً لهذا المشروع (وليس نموذجاً جاهزاً).
#  يعمل بثلاث مراحل مستوحاة من بنية أنظمة NLG الأكاديمية:
#    1) محرك الاستدلال (Inference Engine): يقيّم خطورة الخطأ بقواعد مرجّحة
#    2) مخطط المحتوى (Content Planner): يقرر ماذا يُذكر حسب الخطورة والسياق
#    3) المولّد اللغوي (Surface Realizer): يركّب جملة طبيعية متنوعة + توصية
#  التنويع اللغوي حتمي (deterministic): نفس الخطأ يعطي نفس الوصف دائماً،
#  لكن الأخطاء المختلفة تحصل على صياغات مختلفة — كأن خبيراً يصفها.
# ============================================================================
import hashlib

def _nlg_pick(options, seed_str):
    """اختيار حتمي من بدائل لغوية بناءً على بصمة الخطأ (تنويع متسق)"""
    h = int(hashlib.md5(seed_str.encode('utf-8')).hexdigest(), 16)
    return options[h % len(options)]


def compute_error_severity(geo_info, error_type):
    """
    المرحلة 1 — محرك الاستدلال: حساب درجة خطورة الخطأ (0-100)
    بقواعد مرجّحة تحاكي تقييم مهندس خبير.
    """
    if geo_info is None:
        return 50
    score = 0

    # عامل نوع الخطأ (الناقص أخطر لأنه يترك المجسم مفتوحاً)
    score += {"missing": 35, "wrong": 30, "longer": 22, "shorter": 22}.get(error_type, 20)

    # عامل الحجم: الخطأ الكبير أوضح وأكثر تأثيراً
    length = geo_info.get('length', 0)
    if length > 80:
        score += 30
    elif length > 40:
        score += 20
    else:
        score += 10

    # عامل الموقع: الأخطاء في مركز الرسمة تؤثر على البنية الأساسية
    cell = geo_info.get('grid_cell', 0)
    if cell in (6, 7, 10, 11):       # المربعات المركزية
        score += 20
    elif cell in (1, 4, 13, 16):     # الزوايا
        score += 8
    else:
        score += 14

    # عامل المحور: أخطاء المحاور الإيزومترية تكسر منظور الرسمة
    iso = geo_info.get('iso_axis_ar', '')
    if "إيزومتري" in iso:
        score += 15
    elif "شاقولي" in iso:
        score += 12
    else:
        score += 8

    return min(100, score)


def severity_label(score):
    """تحويل الدرجة الرقمية لتصنيف لفظي"""
    if score >= 75:
        return "حرجة", "🔴"
    elif score >= 55:
        return "متوسطة", "🟠"
    else:
        return "بسيطة", "🟡"


def generate_smart_description(geo_info, error_type="wrong"):
    """
    المرحلتان 2 و3 — مخطط المحتوى + المولّد اللغوي:
    يولّد وصفاً طبيعياً متنوعاً مع تشخيص وتوصية، حسب خطورة الخطأ.
    """
    if geo_info is None:
        return "خطأ غير محدد.", 50, "بسيطة"

    severity = compute_error_severity(geo_info, error_type)
    sev_label, sev_icon = severity_label(severity)

    grid_cell = geo_info.get('grid_cell', None)
    iso = geo_info.get('iso_axis_ar', '')
    length_diff_cm = geo_info.get('length_diff_cm', None)
    length_diff = geo_info.get('length_diff', 0)
    seed = f"{error_type}-{grid_cell}-{geo_info.get('length',0)}-{iso}"

    place = f"المربع رقم {grid_cell}" if grid_cell is not None else "موقع غير محدد"

    # وصف المحور بصياغ متنوعة
    if "إيزومتري يميني" in iso:
        axis_phrase = _nlg_pick(["على المحور الإيزومتري اليميني (30°)",
                                 "باتجاه المحور اليميني للرسم الإيزومتري",
                                 "بميل 30 درجة (المحور اليميني)"], seed + "ax")
    elif "إيزومتري يساري" in iso:
        axis_phrase = _nlg_pick(["على المحور الإيزومتري اليساري (150°)",
                                 "باتجاه المحور اليساري للرسم الإيزومتري",
                                 "بميل 150 درجة (المحور اليساري)"], seed + "ax")
    elif "شاقولي" in iso:
        axis_phrase = _nlg_pick(["بشكل عمودي", "باتجاه شاقولي"], seed + "ax")
    elif "أفقي" in iso:
        axis_phrase = "بشكل أفقي"
    else:
        axis_phrase = ""

    # ===== توليد الجملة القصيرة + التوصية المنفصلة =====
    if error_type == "wrong":
        openers = ["يوجد خط زائد", "خط زائد", "رُصد خط زائد"]
        sentence = f"{_nlg_pick(openers, seed)} {axis_phrase} في {place}"
        recs = ["حذف هذا الخط بالكامل لاستعادة الشكل الصحيح",
                "إزالة هذا الخط لأنه لا ينتمي إلى المسقط الصحيح"]
        rec = _nlg_pick(recs, seed + "r")

    elif error_type == "missing":
        openers = ["يوجد خط ناقص", "خط مفقود", "رُصد خط ناقص"]
        sentence = f"{_nlg_pick(openers, seed)} {axis_phrase} في {place}"
        recs = [f"إضافة هذا الخط في {place} لإكمال المجسم",
                "رسم الخط الناقص لإغلاق البنية الهندسية"]
        rec = _nlg_pick(recs, seed + "r")

    elif error_type in ("longer", "shorter"):
        amount = f"{length_diff_cm} سم" if length_diff_cm is not None else f"{abs(length_diff)} بكسل"
        if error_type == "longer":
            sentence = f"يوجد خط أطول من اللازم في {place} بزيادة {amount}"
            rec = f"تقصير الخط بمقدار {amount}"
        else:
            sentence = f"يوجد خط أقصر من اللازم في {place} بنقصان {amount}"
            rec = f"إطالة الخط بمقدار {amount}"
    else:
        sentence = f"يوجد خطأ في {place}"
        rec = "مراجعة هذا الجزء من الرسمة"

    # نُخزّن التوصية منفصلة في geo_info ليعرضها التقرير بسطر مستقل
    if geo_info is not None:
        geo_info['recommendation'] = rec

    # النص الكامل (يُستخدم في النسخة الكلاسيكية فقط)
    full = f"{sentence}. التوصية: {rec}."
    geo_info['short_desc'] = sentence + "."
    return full, severity, sev_label


def deduplicate_errors(errors, cell_tolerance=0, center_dist=35):
    """
    دمج الأخطاء المكررة/المتقاربة في خطأ واحد لزيادة الدقة.
    خطآن يُعتبران مكررين إذا: نفس نوع الخطأ + نفس المربع (أو متجاوران) +
    مركزاهما متقاربان. هذا يمنع عدّ الخط الواحد مرتين (مثلاً حافتيه).

    يُبقي الخطأ الأعلى خطورةً من كل مجموعة مكررة.
    """
    if not errors:
        return []

    merged = []
    used = [False] * len(errors)

    for i, e in enumerate(errors):
        if used[i]:
            continue
        group = [e]
        used[i] = True
        ci = e.get('grid_cell', -1)
        cx_i, cy_i = e.get('cx', 0), e.get('cy', 0)
        type_i = e.get('error_type', 'wrong')

        for j in range(i + 1, len(errors)):
            if used[j]:
                continue
            ej = errors[j]
            # نفس النوع؟
            if ej.get('error_type', 'wrong') != type_i:
                continue
            # نفس المربع أو متجاور؟
            cj = ej.get('grid_cell', -2)
            same_cell = abs(ci - cj) <= cell_tolerance
            # أو مركزان متقاربان؟
            cx_j, cy_j = ej.get('cx', 999), ej.get('cy', 999)
            close = np.hypot(cx_i - cx_j, cy_i - cy_j) < center_dist
            if same_cell or close:
                group.append(ej)
                used[j] = True

        # من المجموعة، اختر الأعلى خطورة (الأوضح)
        best = max(group, key=lambda x: x.get('severity', 0))
        best['_merged_count'] = len(group)
        merged.append(best)

    return merged


def generate_overall_summary(wrong_locations, length_errors, ssim):
    """
    الخلاصة الذكية: تحليل شامل لكل الأخطاء مجتمعةً —
    التوزيع المكاني، الخطورة الإجمالية، ودرجة دقة الرسمة.
    """
    errors = list(wrong_locations) + list(length_errors)
    n = len(errors)
    if n == 0:
        return "الرسمة سليمة تماماً ومطابقة للمرجع. لا حاجة لأي تعديل.", 100

    # متوسط الخطورة
    severities = [e.get('severity', 50) for e in errors]
    avg_sev = sum(severities) / len(severities)

    # درجة دقة الرسمة (تجمع SSIM وعدد الأخطاء وخطورتها)
    accuracy = max(0, min(100, int(ssim * 70 + (100 - avg_sev) * 0.2 + max(0, 10 - n) * 1.0)))

    # التوزيع المكاني للأخطاء
    cells = [e.get('grid_cell') for e in errors if e.get('grid_cell')]
    region = ""
    if cells:
        avg_cell = sum(cells) / len(cells)
        row = (avg_cell - 1) // 4
        if row >= 2.2:
            region = "تتركز الأخطاء في الجزء السفلي من الرسمة. "
        elif row <= 0.8:
            region = "تتركز الأخطاء في الجزء العلوي من الرسمة. "
        else:
            region = "تتوزع الأخطاء حول منتصف الرسمة. "

    # تصنيف الأنواع
    n_wrong = len(wrong_locations)
    n_len = len(length_errors)
    type_part = []
    if n_wrong:
        type_part.append(f"{n_wrong} خط زائد")
    if n_len:
        type_part.append(f"{n_len} خطأ في الطول")
    types = " و".join(type_part)

    sev_word = "حرجة" if avg_sev >= 75 else ("متوسطة" if avg_sev >= 55 else "بسيطة")

    summary = (f"تحتوي الرسمة على {n} خطأ ({types}). {region}"
               f"الخطورة الإجمالية للأخطاء {sev_word}، "
               f"ودرجة دقة الرسمة المقدّرة {accuracy}%.")
    return summary, accuracy


def ai_describe_error(geo_info, error_type="wrong"):
    """
    الواجهة الموحّدة للمحلل الوصفي الذكي.
    تولّد الوصف الذكي وتخزّن الخطورة داخل geo_info ليستخدمها التقرير.
    """
    desc, severity, sev_label = generate_smart_description(geo_info, error_type)
    if geo_info is not None:
        geo_info['severity'] = severity
        geo_info['severity_label'] = sev_label
    return desc


def detect_length_errors(incomplete, original):
    """
    Detect lines drawn LONGER or SHORTER than they should be.
    Compares each line segment in the incomplete image with the
    corresponding segment in the matched original.

    Returns: list of length-error descriptions (each with geo_info + type)
    """
    length_errors = []

    # استخراج الخطوط من الصورتين باستخدام Hough Transform
    inc_bin = (incomplete < 210).astype(np.uint8) * 255
    orig_bin = (original < 210).astype(np.uint8) * 255

    inc_edges = cv2.Canny(inc_bin, 50, 150)
    orig_edges = cv2.Canny(orig_bin, 50, 150)

    inc_lines = cv2.HoughLinesP(inc_edges, 1, np.pi/180, threshold=30,
                                 minLineLength=25, maxLineGap=8)
    orig_lines = cv2.HoughLinesP(orig_edges, 1, np.pi/180, threshold=30,
                                  minLineLength=25, maxLineGap=8)

    if inc_lines is None or orig_lines is None:
        return length_errors

    def line_props(l):
        x1, y1, x2, y2 = l
        length = np.hypot(x2-x1, y2-y1)
        angle = np.degrees(np.arctan2(y2-y1, x2-x1)) % 180
        mx, my = (x1+x2)/2, (y1+y2)/2
        return length, angle, mx, my

    h, w = incomplete.shape
    used_orig = set()

    for il in inc_lines:
        il_len, il_ang, il_mx, il_my = line_props(il[0])

        # ابحث عن أقرب خط مطابق في المرجع (نفس الزاوية والموقع تقريباً)
        best_match = None
        best_dist = float('inf')
        for j, ol in enumerate(orig_lines):
            ol_len, ol_ang, ol_mx, ol_my = line_props(ol[0])
            # تطابق الزاوية (ضمن 12 درجة)
            ang_diff = min(abs(il_ang - ol_ang), 180 - abs(il_ang - ol_ang))
            if ang_diff > 12:
                continue
            # تطابق الموقع (مركز قريب)
            center_dist = np.hypot(il_mx - ol_mx, il_my - ol_my)
            if center_dist < best_dist and center_dist < 40:
                best_dist = center_dist
                best_match = (j, ol_len, ol_ang, ol_mx, ol_my)

        if best_match is None:
            continue

        j, ol_len, ol_ang, ol_mx, ol_my = best_match
        diff = il_len - ol_len
        # عتبة صارمة: الفرق يجب أن يكون كبيراً وحقيقياً (ليس إزاحة أو ضجيج)
        # شرط 1: فرق أكبر من 45 بكسل (إزاحة الرسم اليدوي عادة < 30)
        # شرط 2: الفرق أكبر من 50% من الطول الصحيح (فرق جوهري وليس طفيف)
        # شرط 3: المركزان قريبان جداً (إزاحة أقل من 18 بكسل) لضمان أنهما نفس الخط
        if abs(diff) > 45 and abs(diff) > 0.5 * ol_len and best_dist < 18:
            err_type = "longer" if diff > 0 else "shorter"

            # بناء geo_info لهذا الخط
            geo = {
                'shape_type_ar': "خط مستقيم", 'shape_type_en': "straight line",
                'orientation_ar': ("أفقي" if il_ang < 15 or il_ang > 165 else
                                   "عمودي" if 75 < il_ang < 105 else "مائل"),
                'orientation_en': "diagonal",
                'straight_ar': "مستقيم", 'straight_en': "straight",
                'role_ar': "ضلع في المجسم", 'role_en': "edge",
                'size_ar': "متوسط", 'size_en': "medium",
                'angle_deg': int(il_ang),
                'straightness': 1.0,
                'length': int(il_len),
                'correct_length': int(ol_len),
                'length_diff': int(diff),
                'cx': il_mx, 'cy': il_my,
            }
            # المحور الإيزومتري
            candidates = {30: "محور إيزومتري يميني (30°)", 90: "محور شاقولي (90°)",
                          150: "محور إيزومتري يساري (150°)", 0: "خط أفقي"}
            best_a = min(candidates.keys(), key=lambda a: min(abs(il_ang-a), abs(il_ang-a+180), abs(il_ang-a-180)))
            geo['iso_axis_ar'] = candidates[best_a]
            geo['iso_axis_en'] = ""

            # الموقع العام (9 مناطق - توافق)
            geo['location_ar'] = (("الأعلى" if il_my < h/3 else "الوسط" if il_my < 2*h/3 else "الأسفل")
                                  + "-" + ("اليسار" if il_mx < w/3 else "الوسط" if il_mx < 2*w/3 else "اليمين"))

            # الموقع الدقيق (16 منطقة) + النسبة المئوية
            px, py = il_mx / w, il_my / h
            h_prec = ("أقصى اليسار" if px < 0.25 else "يسار الوسط" if px < 0.5
                      else "يمين الوسط" if px < 0.75 else "أقصى اليمين")
            v_prec = ("الأعلى" if py < 0.25 else "أعلى المنتصف" if py < 0.5
                      else "أسفل المنتصف" if py < 0.75 else "الأسفل")
            geo['precise_loc_ar'] = f"{v_prec} {h_prec}"
            geo['pct_x'] = int(px * 100)
            geo['pct_y'] = int(py * 100)
            # رقم المربع في شبكة 4×4
            gcol = min(int(px * 4), 3); grow = min(int(py * 4), 3)
            geo['grid_cell'] = grow * 4 + gcol + 1

            geo['ai_description'] = ai_describe_error(geo, error_type=err_type)
            geo['error_type'] = err_type
            length_errors.append(geo)

    return length_errors


def detect_wrong_lines(incomplete, original):
    """
    Detect WRONG lines in the incomplete image with detailed AI analysis.
    Strong misalignment tolerance to avoid false positives.
    Returns: binary mask + list of detailed error descriptions
    """
    # Blur to reduce misalignment noise
    inc_blur = cv2.GaussianBlur(incomplete, (5, 5), 0)
    orig_blur = cv2.GaussianBlur(original, (5, 5), 0)

    # Binary representation of both images
    inc_binary = (incomplete < 210).astype(np.uint8)
    orig_binary = (original < 210).astype(np.uint8)

    # هامش تسامح كبير للإزاحة (نواة 9×9 = ~4px) لتجاهل اختلافات الرسم اليدوي
    kernel_tol = np.ones((9, 9), np.uint8)
    orig_dilated = cv2.dilate(orig_binary, kernel_tol, iterations=1)

    # Wrong lines = lines in incomplete but NOT in (tolerant) original
    wrong = inc_binary & ~orig_dilated

    # تأكيد بطريقة الفرق: بكسلات أغمق بكثير في المدخل (عتبة 50 بدل 30)
    darker_in_inc = (orig_blur.astype(np.int16) - inc_blur.astype(np.int16)) > 50
    darker_in_inc = darker_in_inc.astype(np.uint8)

    # دمج بشرط AND: يجب أن تُكتشف بالطريقتين معاً لتقليل الإيجابيات الكاذبة
    wrong_combined = (wrong & cv2.dilate(darker_in_inc, np.ones((5,5),np.uint8), 1)).astype(np.uint8)

    # وصّل أجزاء الخط المتقطّعة: إغلاق قوي لدمج أجزاء الخط الواحد
    # (الخط الواحد قد يتقطّع لأجزاء عند تقاطعه مع خطوط الشكل، نوصّلها)
    wrong_combined = cv2.morphologyEx(wrong_combined, cv2.MORPH_CLOSE,
                                       np.ones((13, 13), np.uint8), iterations=2)

    # أزل النقاط الصغيرة جداً المعزولة فقط (نواة صغيرة لئلا نأكل الخط)
    wrong_combined = cv2.morphologyEx(wrong_combined, cv2.MORPH_OPEN,
                                       np.ones((2, 2), np.uint8), iterations=1)

    # Filter by size and analyze each error
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(wrong_combined, connectivity=8)

    wrong_clean = np.zeros_like(wrong_combined)
    wrong_locations = []

    h, w = incomplete.shape
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]

        # عتبة مساحة معقولة (40): تكفي لتمييز الخط الحقيقي عن الضجيج
        if area > 40:
            # استرجع الخط الكامل: كل البكسلات الداكنة المتصلة بمنطقة الخطأ
            # هذا يضمن تلوين الخط الغلط كاملاً وليس أجزاء منه
            region = (labels == i).astype(np.uint8)
            region_dilated = cv2.dilate(region, np.ones((7, 7), np.uint8), 1)
            full_line = (region_dilated & inc_binary).astype(np.uint8)
            wrong_clean[full_line > 0] = 1

            # Smart geometric analysis على الخط الكامل
            geo_info = analyze_error_geometry(full_line, (h, w))
            if geo_info is not None:
                geo_info['area'] = area
                geo_info['error_id'] = i
                geo_info['error_type'] = "wrong"
                # AI-powered natural language description
                geo_info['ai_description'] = ai_describe_error(geo_info, error_type="wrong")
                wrong_locations.append(geo_info)

    return wrong_clean, wrong_locations


def make_corrected_result(incomplete, completed, missing_mask, wrong_mask, wrong_locations):
    """
    Create visualization with:
    - Red: new/completed lines (missing parts)
    - Green: wrong lines (should be removed) - colored COMPLETELY
    - Corrected version with wrong lines removed
    """
    h, w = incomplete.shape

    # Start with incomplete image
    rgb = np.stack([incomplete, incomplete, incomplete], axis=-1).astype(np.float32)

    # 1. Mark WRONG lines in GREEN - القناع صار كاملاً من detect_wrong_lines
    if np.any(wrong_mask):
        green_lines = (wrong_mask == 1)
        # توسيع بسيط ليغطي سماكة الخط كاملة
        green_lines = cv2.dilate(green_lines.astype(np.uint8), np.ones((2, 2), np.uint8), 1).astype(bool)
        rgb[green_lines, 0] = 30
        rgb[green_lines, 1] = 200
        rgb[green_lines, 2] = 30

    # 2. Mark MISSING/NEW lines in RED
    if missing_mask is not None:
        missing_region = (missing_mask == 0)
        inc_lines = (incomplete < 200)
        comp_lines = (completed < 180)
        new_lines_mask = comp_lines & ~inc_lines & missing_region

        # Red on new lines
        rgb[new_lines_mask, 0] = 220
        rgb[new_lines_mask, 1] = 30
        rgb[new_lines_mask, 2] = 30

    return rgb.astype(np.uint8)


def make_red_result(incomplete, completed, mask=None):
    """
    Show THIN red lines only on actual line pixels (not the whole missing area)
    """
    h, w = incomplete.shape

    # Start with incomplete image as background
    rgb = np.stack([incomplete, incomplete, incomplete], axis=-1).astype(np.float32)

    # Find where new lines are: dark in completed but not in incomplete
    inc_lines = (incomplete < 200)
    comp_lines = (completed < 180)  # stricter threshold for thinner lines

    # New lines only (thin)
    new_lines_mask = comp_lines & ~inc_lines

    # Restrict to missing region if provided
    if mask is not None:
        missing_region = (mask == 0)
        new_lines_mask = new_lines_mask & missing_region

        # Clean the missing region background (keep it same as original)
        # but don't clean it too aggressively
        # Use the completed image's light areas (not dark lines) as background
        comp_background = (completed >= 180)
        clean_area = missing_region & comp_background
        for c in range(3):
            rgb[clean_area, c] = completed[clean_area]

    # Paint ONLY the line pixels in red (thin)
    red_r, red_g, red_b = 220.0, 30.0, 30.0
    rgb[new_lines_mask, 0] = red_r
    rgb[new_lines_mask, 1] = red_g
    rgb[new_lines_mask, 2] = red_b

    return rgb.astype(np.uint8)


# ==================== GUI ====================
# لوحة ألوان عصرية فاتحة (مستوحاة من تصميم تطبيقات الموبايل الحديثة)
COL_BG       = "#eef1fb"   # خلفية فاتحة (أبيض مزرق)
COL_CARD     = "#ffffff"   # بطاقات بيضاء
COL_CARD2    = "#f4f6fc"   # خلفية ثانوية فاتحة جداً
COL_ACCENT   = "#5b3df5"   # البنفسجي المميز (اللون الأساسي)
COL_ACCENT2  = "#7c5cfc"   # بنفسجي فاتح
COL_PILL     = "#15172b"   # الحبوب الداكنة (الأزرار السوداء)
COL_GREEN    = "#22c55e"   # أخضر
COL_TEXT     = "#1a1d3a"   # نص داكن (على خلفية فاتحة)
COL_MUTED    = "#8b90b0"   # نص خافت
COL_BORDER   = "#dfe3f5"   # حدود فاتحة
COL_WHITE    = "#ffffff"   # أبيض

# ألوان الأيقونات الملوّنة (زي الصورة المرجعية)
ICON_GREEN   = "#3ddc84"   # أخضر (أندرويد)
ICON_BLUE    = "#0ea5e9"   # أزرق
ICON_PURPLE  = "#a78bfa"   # بنفسجي
ICON_YELLOW  = "#fbbf24"   # أصفر
ICON_PINK    = "#ec4899"   # وردي


class HoverButton(tk.Button):
    """زر مع تأثير hover - يستخدم فقط في وضع tkinter العادي (fallback)"""
    def __init__(self, master, hover_bg=None, **kw):
        super().__init__(master, **kw)
        self.default_bg = kw.get('bg', COL_CARD)
        self.hover_bg = hover_bg or COL_ACCENT
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)
    def _on_enter(self, e): self['bg'] = self.hover_bg
    def _on_leave(self, e): self['bg'] = self.default_bg


class App:
    def __init__(self, root):
        self.root = root
        self.root.title("Geometric Drawing Completion  •  نظام إكمال الرسومات الهندسية")
        self.root.geometry("1300x820")
        self.root.minsize(1120, 720)

        self.model = None
        self.img_array = None
        self.img_ratio = 1.0
        self.img_orig_size = (256, 256)
        self.database_paths = []
        self.fig = None
        self.canvas = None
        self.deep_extractor = None
        self.last_report = None  # آخر تقرير أخطاء (ليُفتح بالزر)

        self._load_database()
        self._load_model()
        self._load_deep_extractor()

        if HAS_CTK:
            self._build_ctk_ui()
        else:
            self._build_classic_ui()

    # ============================================================
    #  الواجهة الأنيقة بـ customtkinter
    # ============================================================
    def _build_ctk_ui(self):
        self.root.configure(fg_color=COL_BG)

        # ---------- Header (عربي صحيح، RTL) ----------
        header = ctk.CTkFrame(self.root, fg_color="transparent")
        header.pack(fill="x", padx=34, pady=(22, 6))

        title_box = ctk.CTkFrame(header, fg_color="transparent")
        title_box.pack(side="right")
        title_line = ctk.CTkFrame(title_box, fg_color="transparent")
        title_line.pack(anchor="e")
        ctk.CTkLabel(title_line, text=ar("بالذكاء الاصطناعي"),
                     font=("Segoe UI", 24, "bold"), text_color=COL_ACCENT).pack(side="right", padx=(8, 0))
        ctk.CTkLabel(title_line, text=ar("نظام إكمال الرسومات الهندسية"),
                     font=("Segoe UI", 24, "bold"), text_color=COL_TEXT).pack(side="right")
        ctk.CTkLabel(title_box, text=ar("اكتشف الأخطاء وأكمل الرسمة تلقائياً"),
                     font=("Segoe UI", 12), text_color=COL_MUTED).pack(anchor="e", pady=(2, 0))

        # شارة المعالج (حبة دائرية)
        # (أُزيلت شارة المعالج CPU بناءً على طلب المستخدم)

        # ---------- بطاقة التحكم مع elevation (ظل) ----------
        ctrl_shadow = ctk.CTkFrame(self.root, fg_color="#d8dcf0", corner_radius=24)
        ctrl_shadow.pack(fill="x", padx=34, pady=(8, 14))
        ctrl = ctk.CTkFrame(ctrl_shadow, fg_color=COL_CARD, corner_radius=22)
        ctrl.pack(fill="x", padx=2, pady=(2, 5))

        # الصف الأول: الملفات (أزرار دائرية، RTL)
        row1 = ctk.CTkFrame(ctrl, fg_color="transparent")
        row1.pack(fill="x", padx=22, pady=(20, 12))

        # عدّاد قاعدة البيانات (يمين)
        self.db_chip = ctk.CTkFrame(row1, fg_color=COL_CARD2, corner_radius=20)
        self.db_chip.pack(side="right")
        self.db_label = ctk.CTkLabel(self.db_chip, text=ar(f"{len(self.database_paths)} صورة"),
                                      font=("Segoe UI", 13, "bold"), text_color=COL_TEXT)
        self.db_label.pack(side="right", padx=(5, 16), pady=8)
        ctk.CTkLabel(self.db_chip, text="●", font=("Segoe UI", 13),
                     text_color=ICON_GREEN).pack(side="right", padx=(14, 0), pady=8)

        # زر قاعدة البيانات - حبة دائرية داكنة مع حدود
        self.btn_db = ctk.CTkButton(row1, text=ar("مجلد قاعدة البيانات"), width=200, height=46,
                                     font=("Segoe UI", 14, "bold"), corner_radius=23,
                                     fg_color=COL_PILL, hover_color="#2a2d45",
                                     border_width=2, border_color="#2d3050",
                                     text_color=COL_WHITE, command=self.select_database)
        self.btn_db.pack(side="right", padx=(14, 0))

        # زر اختر صورة - حبة دائرية بنفسجية مع حدود
        self.btn_image = ctk.CTkButton(row1, text=ar("اختر صورة"), width=150, height=46,
                                        font=("Segoe UI", 14, "bold"), corner_radius=23,
                                        fg_color=COL_ACCENT, hover_color=COL_ACCENT2,
                                        border_width=2, border_color="#7c5cfc",
                                        text_color=COL_WHITE, command=self.load_image)
        self.btn_image.pack(side="right", padx=(12, 0))

        # خط فاصل خفيف
        ctk.CTkFrame(ctrl, height=1, fg_color=COL_BORDER).pack(fill="x", padx=22, pady=2)

        # الصف الثاني: الإعدادات + التشغيل (RTL)
        row2 = ctk.CTkFrame(ctrl, fg_color="transparent")
        row2.pack(fill="x", padx=22, pady=(12, 20))

        # وضع المعالجة ثابت: PConv + مطابقة (أُزيل الزر من الواجهة)
        self.mode_var = ctk.StringVar(value="pconv")

        # قيمة DPI ثابتة (أُزيل الحقل من الواجهة، تُستخدم للتحويل لسنتيمتر)
        self.dpi_var = ctk.StringVar(value="96")

        # الزر الرئيسي - حبة دائرية بنفسجية كبيرة مع ظل (elevation) وحدود
        # الزر الرئيسي - حبة دائرية بنفسجية كبيرة بحدود أنيقة
        self.btn_run = ctk.CTkButton(row2, text=ar("حلّل وأكمل الرسمة"), width=210, height=50,
                                     font=("Segoe UI", 15, "bold"), corner_radius=25,
                                     fg_color=COL_ACCENT, hover_color=COL_ACCENT2,
                                     border_width=2, border_color="#8b6cff",
                                     text_color=COL_WHITE, command=self.run_completion)
        self.btn_run.pack(side="left", padx=(0, 0))

        # زر الحفظ - حبة دائرية داكنة بحدود
        self.btn_save = ctk.CTkButton(row2, text=ar("حفظ"), width=100, height=50,
                                      font=("Segoe UI", 13, "bold"), corner_radius=25,
                                      fg_color=COL_PILL, hover_color="#2a2d45",
                                      border_width=2, border_color="#2d3050",
                                      text_color=COL_WHITE, command=self.save_result)
        self.btn_save.pack(side="left", padx=(0, 10))

        # زر تقرير الأخطاء - حبة دائرية بحدود بنفسجية (outline)
        self.btn_report = ctk.CTkButton(row2, text=ar("تقرير الأخطاء"), width=130, height=50,
                                        font=("Segoe UI", 13, "bold"), corner_radius=25,
                                        fg_color=COL_WHITE, hover_color=COL_CARD2,
                                        border_width=2, border_color=COL_ACCENT,
                                        text_color=COL_ACCENT, command=self.show_error_report)
        self.btn_report.pack(side="left", padx=(0, 10))

        # ---------- منطقة العرض مع elevation ----------
        disp_shadow = ctk.CTkFrame(self.root, fg_color="#d8dcf0", corner_radius=24)
        disp_shadow.pack(fill="both", expand=True, padx=34, pady=(0, 10))
        self.display_card = ctk.CTkFrame(disp_shadow, fg_color=COL_CARD, corner_radius=22)
        self.display_card.pack(fill="both", expand=True, padx=2, pady=(2, 5))

        self.canvas_frame = tk.Frame(self.display_card, bg=COL_CARD)
        self.canvas_frame.pack(fill="both", expand=True, padx=12, pady=12)

        # رسالة ترحيب
        self.welcome = ctk.CTkFrame(self.canvas_frame, fg_color=COL_CARD)
        self.welcome.pack(fill="both", expand=True)
        wbox = ctk.CTkFrame(self.welcome, fg_color="transparent")
        wbox.place(relx=0.5, rely=0.5, anchor="center")
        # حبة أيقونة كبيرة بنفسجية
        icon_circle = ctk.CTkFrame(wbox, fg_color=COL_CARD2, corner_radius=50, width=100, height=100)
        icon_circle.pack(pady=(0, 18)); icon_circle.pack_propagate(False)
        ctk.CTkLabel(icon_circle, text="◣◢", font=("Segoe UI", 40, "bold"),
                     text_color=COL_ACCENT).pack(expand=True)
        ctk.CTkLabel(wbox, text=ar("اختر صورة رسمة هندسية للبدء"),
                     font=("Segoe UI", 17, "bold"), text_color=COL_TEXT).pack(pady=(0, 6))
        ctk.CTkLabel(wbox, text=ar("سيقوم النظام بإيجاد أفضل مطابقة، إكمال الناقص، وكشف الأخطاء"),
                     font=("Segoe UI", 12), text_color=COL_MUTED).pack()

        # ---------- شريط الحالة ----------
        sbar = ctk.CTkFrame(self.root, fg_color=COL_CARD, corner_radius=16, height=40)
        sbar.pack(fill="x", padx=34, pady=(0, 14))
        self.status = ctk.CTkLabel(sbar,
            text=ar(f"جاهز   •   المعالج: {DEVICE.upper()}   •   قاعدة البيانات: {len(self.database_paths)} صورة"),
            font=("Segoe UI", 12), text_color=COL_MUTED, anchor="e")
        self.status.pack(side="right", fill="x", padx=18, pady=9)

    def _on_mode_change(self, value):
        """تحديث وضع المعالجة من الزر المقسّم (يكشف PConv حتى بعد المعالجة بـ ar)"""
        self.mode_var.set("pconv" if "PConv" in value else "matching")

    # ============================================================
    #  الواجهة العادية (fallback إذا customtkinter غير منصّب)
    # ============================================================
    def _build_classic_ui(self):
        root = self.root
        root.configure(bg=COL_BG)

        header = tk.Frame(root, bg=COL_BG, pady=14); header.pack(fill=tk.X, padx=24)
        title_row = tk.Frame(header, bg=COL_BG); title_row.pack(fill=tk.X)
        # الشعار يسار، العنوان يمين (RTL)
        tk.Label(title_row, text="◣◢", font=("Segoe UI", 22, "bold"),
                 fg=COL_ACCENT, bg=COL_BG).pack(side=tk.LEFT, padx=(0, 12))
        title_box = tk.Frame(title_row, bg=COL_BG); title_box.pack(side=tk.RIGHT)
        tk.Label(title_box, text=ar("نظام إكمال الرسومات الهندسية بالذكاء الاصطناعي"),
                 font=("Segoe UI", 19, "bold"), fg=COL_TEXT, bg=COL_BG).pack(anchor="e")
        tk.Label(title_box, text=ar("اكتشف الأخطاء وأكمل الرسمة تلقائياً"),
                 font=("Segoe UI", 10), fg=COL_MUTED, bg=COL_BG).pack(anchor="e")

        ctrl = tk.Frame(root, bg=COL_CARD, padx=20, pady=16)
        ctrl.pack(fill=tk.X, padx=24, pady=14)
        row = tk.Frame(ctrl, bg=COL_CARD); row.pack(fill=tk.X)
        self.db_label = tk.Label(row, text=ar(f"{len(self.database_paths)} صورة"),
                                  font=("Segoe UI", 10, "bold"), fg=COL_GREEN, bg=COL_CARD)
        self.db_label.pack(side=tk.RIGHT, padx=(12, 0))
        self.btn_db = HoverButton(row, text=ar("مجلد قاعدة البيانات"), hover_bg=COL_ACCENT2,
                                   font=("Segoe UI", 10, "bold"), bg=COL_PILL, fg=COL_WHITE,
                                   relief=tk.FLAT, padx=16, pady=9, cursor="hand2",
                                   highlightbackground="#2d3050", highlightthickness=2,
                                   command=self.select_database)
        self.btn_db.pack(side=tk.RIGHT, padx=(12, 0))
        self.btn_image = HoverButton(row, text=ar("اختر صورة"), hover_bg=COL_ACCENT2,
                                      font=("Segoe UI", 10, "bold"), bg=COL_ACCENT, fg=COL_WHITE,
                                      relief=tk.FLAT, padx=16, pady=9, cursor="hand2",
                                      highlightbackground="#7c5cfc", highlightthickness=2,
                                      command=self.load_image)
        self.btn_image.pack(side=tk.RIGHT, padx=(8, 0))

        row2 = tk.Frame(ctrl, bg=COL_CARD); row2.pack(fill=tk.X, pady=(14, 0))
        self.mode_var = tk.StringVar(value="matching")
        for text, val in [("مطابقة فقط", "matching"), ("PConv + مطابقة", "pconv")]:
            tk.Radiobutton(row2, text=ar(text), variable=self.mode_var, value=val,
                          font=("Segoe UI", 10), bg=COL_CARD, fg=COL_TEXT,
                          selectcolor=COL_CARD2, activebackground=COL_CARD,
                          activeforeground=COL_ACCENT, bd=0).pack(side=tk.RIGHT, padx=4)
        # قيمة DPI ثابتة (أُزيل الحقل من الواجهة)
        self.dpi_var = tk.StringVar(value="96")
        self.btn_run = HoverButton(row2, text=ar("حلّل وأكمل الرسمة"), hover_bg="#ff5c75",
                                    font=("Segoe UI", 11, "bold"), bg=COL_ACCENT, fg="white",
                                    relief=tk.FLAT, padx=22, pady=9, cursor="hand2",
                                    command=self.run_completion)
        self.btn_run.pack(side=tk.LEFT, padx=(0, 10))
        self.btn_save = HoverButton(row2, text=ar("حفظ"), hover_bg=COL_GREEN,
                                     font=("Segoe UI", 10, "bold"), bg=COL_PILL, fg=COL_WHITE,
                                     relief=tk.FLAT, padx=18, pady=9, cursor="hand2",
                                     command=self.save_result)
        self.btn_save.pack(side=tk.LEFT)
        self.btn_report = HoverButton(row2, text=ar("تقرير الأخطاء"), hover_bg=COL_ACCENT2,
                                       font=("Segoe UI", 10, "bold"), bg=COL_WHITE, fg=COL_ACCENT,
                                       relief=tk.FLAT, padx=16, pady=9, cursor="hand2",
                                       highlightbackground=COL_ACCENT, highlightthickness=2,
                                       command=self.show_error_report)
        self.btn_report.pack(side=tk.LEFT, padx=(0, 10))

        self.canvas_frame = tk.Frame(root, bg=COL_BG)
        self.canvas_frame.pack(fill=tk.BOTH, expand=True, padx=24, pady=(0, 8))
        self.welcome = tk.Frame(self.canvas_frame, bg=COL_CARD)
        self.welcome.pack(fill=tk.BOTH, expand=True)
        wbox = tk.Frame(self.welcome, bg=COL_CARD); wbox.place(relx=0.5, rely=0.5, anchor="center")
        tk.Label(wbox, text="◣◢", font=("Segoe UI", 48, "bold"), fg=COL_ACCENT, bg=COL_CARD).pack()
        tk.Label(wbox, text=ar("اختر صورة رسمة هندسية للبدء"),
                 font=("Segoe UI", 14, "bold"), fg=COL_TEXT, bg=COL_CARD).pack(pady=(12, 4))
        tk.Label(wbox, text=ar("سيقوم النظام بإيجاد أفضل مطابقة، إكمال الناقص، وكشف الأخطاء"),
                 font=("Segoe UI", 10), fg=COL_MUTED, bg=COL_CARD).pack()

        status_frame = tk.Frame(root, bg=COL_CARD, height=32)
        status_frame.pack(side=tk.BOTTOM, fill=tk.X)
        self.status = tk.Label(status_frame,
            text=ar(f"جاهز  •  المعالج: {DEVICE.upper()}  •  قاعدة البيانات: {len(self.database_paths)} صورة"),
            font=("Segoe UI", 9), fg=COL_MUTED, bg=COL_CARD, anchor="e")
        self.status.pack(side=tk.RIGHT, fill=tk.X, padx=12, pady=6)

    def _load_database(self):
        """Load database from 'database' folder"""
        db_folder = "database"
        if os.path.exists(db_folder):
            self.database_paths = sorted([
                p for p in glob.glob(os.path.join(db_folder, "*.*"))
                if p.lower().endswith(('.png','.jpg','.jpeg','.bmp'))
            ])

    def _load_model(self):
        """Auto-load PConv model"""
        model_path = "best_pconv.pth"
        if os.path.exists(model_path):
            try:
                self.model = PConvUNet().to(DEVICE)
                ckpt = torch.load(model_path, map_location=DEVICE)
                self.model.load_state_dict(ckpt['model_state_dict'])
                self.model.eval()
            except:
                self.model = None

    def _load_deep_extractor(self):
        """Load ResNet50 AI model for deep feature extraction"""
        try:
            self.deep_extractor = DeepFeatureExtractor()
        except Exception as e:
            print(f"Failed to load AI model: {e}")
            self.deep_extractor = None

    def select_database(self):
        folder = filedialog.askdirectory(title="Select folder with original drawings")
        if folder:
            self.database_paths = sorted([
                p for p in glob.glob(os.path.join(folder, "*.*"))
                if p.lower().endswith(('.png','.jpg','.jpeg','.bmp'))
            ])
            self.db_label.configure(text=ar(f"{len(self.database_paths)} صورة"))
            self.status.configure(text=ar(f"تم تحميل قاعدة البيانات: {len(self.database_paths)} صورة"))

    def _hide_welcome(self):
        """إخفاء رسالة الترحيب عند أول استخدام"""
        if hasattr(self, 'welcome') and self.welcome is not None:
            self.welcome.destroy()
            self.welcome = None

    def load_image(self):
        path = filedialog.askopenfilename(title="Select Incomplete Drawing",
                                           filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp")])
        if path:
            self._hide_welcome()
            self.img_array, self.img_ratio, self.img_orig_size = load_and_process(path, IMAGE_SIZE, return_scale=True)
            self.status.configure(text=ar(f"تم تحميل: {os.path.basename(path)}"))
            if self.canvas: self.canvas.get_tk_widget().destroy()
            self.fig, ax = plt.subplots(1, 1, figsize=(4, 4), facecolor=COL_CARD)
            ax.imshow(self.img_array, cmap='gray')
            ax.set_title(ar('الرسمة المُدخلة'), fontsize=13, color=COL_TEXT, pad=12)
            ax.axis('off'); ax.set_facecolor(COL_CARD)
            self.fig.tight_layout()
            self.canvas = FigureCanvasTkAgg(self.fig, self.canvas_frame)
            self.canvas.draw()
            self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def px_to_cm(self, pixels_256):
        """
        تحويل دقيق من بكسل (في صورة 256) إلى سنتيمتر.
        الخطوات: بكسل256 -> بكسل أصلي (÷ نسبة التحجيم) -> cm (÷ DPI × 2.54)
        """
        try:
            dpi = float(self.dpi_var.get())
            if dpi <= 0:
                dpi = 96.0
        except (ValueError, AttributeError):
            dpi = 96.0
        # حوّل من بكسل 256 إلى بكسل الصورة الأصلية
        ratio = self.img_ratio if self.img_ratio and self.img_ratio > 0 else 1.0
        pixels_original = pixels_256 / ratio
        # حوّل من بكسل أصلي إلى سنتيمتر (1 إنش = 2.54 cm)
        cm = (pixels_original / dpi) * 2.54
        return cm

    def run_completion(self):
        if self.img_array is None:
            messagebox.showwarning("Warning", "Select an image first!"); return
        if len(self.database_paths) == 0:
            messagebox.showwarning("Warning", "No database! Put original images in 'database' folder\nor click 'Select Database Folder'"); return

        mode = self.mode_var.get()
        if mode == "pconv" and self.model is None:
            messagebox.showwarning("Warning", "PConv model not found!\nPut best_pconv.pth in same folder\nUsing Matching Only mode instead")
            mode = "matching"

        self.status.configure(text="AI Matching..."); self.root.update()

        # Step 1: Find best match using AI + traditional algorithms
        scores = find_best_match(self.img_array, self.database_paths, self.deep_extractor)
        best = scores[0]
        matched_original = best['image']

        # Step 1b: محاذاة الصورة المدخلة مع المرجع لإزالة الإزاحة
        # هذا يمنع اعتبار الخطوط المزاحة قليلاً كأخطاء وهمية
        self.status.configure(text="Aligning images..."); self.root.update()
        self.img_array = align_to_reference(self.img_array, matched_original)

        if mode == "matching":
            # === Mode 1: Matching Only ===
            mask = detect_missing_mask(self.img_array, matched_original)
            missing = (mask == 0)
            completed = self.img_array.copy()
            completed[missing] = matched_original[missing]
            method_name = "Smart Matching"

        else:
            # === Mode 2: PConv + Matching ===
            self.status.configure(text="Running PConv..."); self.root.update()
            mask = detect_missing_mask(self.img_array, matched_original)

            with torch.no_grad():
                img_t = torch.FloatTensor(self.img_array.astype(np.float32)/255.).unsqueeze(0).unsqueeze(0).to(DEVICE)
                mask_t = torch.FloatTensor(mask).unsqueeze(0).unsqueeze(0).to(DEVICE)
                pconv_output = self.model(img_t, mask_t)
            pconv_np = (pconv_output[0,0].cpu().numpy() * 255).astype(np.uint8)

            completed = self.img_array.copy()
            missing = (mask == 0)
            blended = (0.6 * pconv_np.astype(np.float32) + 0.4 * matched_original.astype(np.float32))
            completed[missing] = blended.astype(np.uint8)[missing]
            method_name = "PConv + Matching"

        # Step 2: Detect WRONG lines using AI comparison
        self.status.configure(text="AI detecting wrong lines..."); self.root.update()
        wrong_mask, wrong_locations = detect_wrong_lines(self.img_array, matched_original)

        # Step 2b: Detect LENGTH errors (lines too long or too short)
        self.status.configure(text="AI detecting length errors..."); self.root.update()
        length_errors = detect_length_errors(self.img_array, matched_original)

        # تحويل فرق الطول إلى سنتيمتر وإعادة توليد الوصف
        for err in length_errors:
            diff_px = abs(err.get('length_diff', 0))
            err['length_diff_cm'] = round(self.px_to_cm(diff_px), 2)
            err['length_cm'] = round(self.px_to_cm(err.get('length', 0)), 2)
            err['correct_length_cm'] = round(self.px_to_cm(err.get('correct_length', 0)), 2)
            # أعد توليد الوصف ليشمل القياس بالسنتيمتر
            err['ai_description'] = ai_describe_error(err, error_type=err.get('error_type', 'longer'))

        # دمج الأخطاء المكررة/المتقاربة لزيادة الدقة (يمنع عدّ الخط الواحد مرتين)
        wrong_locations = deduplicate_errors(wrong_locations)
        length_errors = deduplicate_errors(length_errors)

        # Step 3: Build corrected image
        # الشكل الكامل: الخطوط الأصلية بالأسود + الخطوط المُكملة (الناقصة) بالأحمر
        self.status.configure(text="Building corrected image..."); self.root.update()

        # نبدأ من المرجع الصحيح (الشكل الكامل بالأسود)
        corrected_rgb = np.stack([matched_original, matched_original, matched_original], axis=-1).astype(np.uint8)

        # تلوين الخطوط الناقصة (اللي كانت مفقودة بالمدخل) بالأحمر
        # = خطوط موجودة بالمرجع وغير موجودة بالمدخل
        if mask is not None:
            inc_lines = (self.img_array < 200)
            ref_lines = (matched_original < 180)
            # الخطوط الناقصة = موجودة بالمرجع، مش موجودة بالمدخل (مع هامش تسامح)
            inc_dilated = cv2.dilate(inc_lines.astype(np.uint8), np.ones((5,5), np.uint8), 1)
            missing_lines_mask = ref_lines & (inc_dilated == 0)
            # تنظيف الضجيج الصغير
            missing_lines_mask = cv2.morphologyEx(missing_lines_mask.astype(np.uint8),
                                                   cv2.MORPH_OPEN, np.ones((2,2), np.uint8))
            missing_lines_mask = missing_lines_mask.astype(bool)

            corrected_rgb[missing_lines_mask, 0] = 220
            corrected_rgb[missing_lines_mask, 1] = 30
            corrected_rgb[missing_lines_mask, 2] = 30

        corrected = corrected_rgb

        # Step 4: Create visualization (red=new, green=wrong)
        result_with_errors = make_corrected_result(
            self.img_array, completed, mask, wrong_mask, wrong_locations
        )

        # Display results - 4 columns: Input, Best Match, Errors Detection, Corrected
        self._hide_welcome()
        if self.canvas: self.canvas.get_tk_widget().destroy()

        self.fig, axes = plt.subplots(1, 4, figsize=(18, 4.5), facecolor=COL_CARD)
        self.fig.subplots_adjust(wspace=0.08, top=0.85, bottom=0.04, left=0.02, right=0.98)

        axes[0].imshow(self.img_array, cmap='gray')
        axes[0].set_title(ar('① المُدخل'), fontsize=13, color=COL_TEXT, pad=10, fontweight='bold')
        axes[0].axis('off'); axes[0].set_facecolor(COL_CARD)

        axes[1].imshow(matched_original, cmap='gray')
        axes[1].set_title(ar(f'② أفضل مطابقة') + f'\nDeep: {best["deep"]:.2f}  •  SSIM: {best["ssim"]:.2f}',
                          fontsize=11, color=COL_ACCENT, pad=10, fontweight='bold')
        axes[1].axis('off'); axes[1].set_facecolor(COL_CARD)

        axes[2].imshow(result_with_errors)
        axes[2].set_title(ar('③ التحليل + الشبكة') + '\n' + ar('🔴 ناقص   🟢 زائد'),
                          fontsize=11, color=COL_TEXT, pad=10, fontweight='bold')
        axes[2].axis('off'); axes[2].set_facecolor(COL_CARD)

        # === رسم شبكة 4×4 مرقّمة على صورة التحليل ===
        img_h, img_w = result_with_errors.shape[:2]
        step_x = img_w / 4
        step_y = img_h / 4

        # خطوط الشبكة
        for i in range(1, 4):
            axes[2].axhline(y=i*step_y, color='cyan', linewidth=0.7, alpha=0.5)
            axes[2].axvline(x=i*step_x, color='cyan', linewidth=0.7, alpha=0.5)

        # أرقام المربعات (1-16) في زاوية كل مربع
        for row in range(4):
            for col in range(4):
                cell_num = row * 4 + col + 1
                tx = col * step_x + 5
                ty = row * step_y + 18
                axes[2].text(tx, ty, str(cell_num), fontsize=9, color='cyan',
                             weight='bold', alpha=0.8,
                             bbox=dict(boxstyle='round,pad=0.15', facecolor='black',
                                       edgecolor='cyan', linewidth=0.6, alpha=0.6))

        # تمييز المربعات اللي فيها أخطاء بإطار أصفر
        error_cells = set()
        for loc in wrong_locations:
            if 'grid_cell' in loc:
                error_cells.add(loc['grid_cell'])
        for loc in length_errors:
            if 'grid_cell' in loc:
                error_cells.add(loc['grid_cell'])

        for cell in error_cells:
            r = (cell - 1) // 4
            c = (cell - 1) % 4
            rect = plt.Rectangle((c*step_x, r*step_y), step_x, step_y,
                                  fill=False, edgecolor='yellow', linewidth=2.5)
            axes[2].add_patch(rect)

        axes[3].imshow(corrected)
        axes[3].set_title(ar('④ المُصحّحة') + '\n' + ar('الجزء المُكمل بالأحمر'),
                          fontsize=11, color=COL_GREEN, pad=10, fontweight='bold')
        axes[3].axis('off'); axes[3].set_facecolor(COL_CARD)

        self.canvas = FigureCanvasTkAgg(self.fig, self.canvas_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Build error report
        n_wrong = len(wrong_locations)
        n_length = len(length_errors)
        n_total = n_wrong + n_length

        # فحص جودة المطابقة: SSIM يقيس مدى تطابق المدخل مع أفضل صورة
        ssim_score = best['ssim']
        # إذا SSIM منخفض، المطابقة ضعيفة = الشكل غير موجود بدقة في الداتابيس
        match_is_weak = ssim_score < 0.75

        if n_total > 0:
            error_report = f"⚠️ {n_wrong} خط زائد + {n_length} خطأ طول"
        else:
            error_report = "✓ لا أخطاء"

        self.status.configure(text=ar(f"تم! دقة المطابقة SSIM: {ssim_score:.2f}  •  {error_report}"))

        # خزّن بيانات آخر تقرير (ليُفتح لاحقاً بزر "تقرير الأخطاء")
        # الخلاصة الذكية (يولّدها النظام الخبير NLG)
        smart_summary, accuracy = generate_overall_summary(wrong_locations, length_errors, ssim_score)

        self.last_report = {
            'weak': match_is_weak,
            'ssim': ssim_score,
            'n_total': n_total,
            'n_wrong': n_wrong,
            'n_length': n_length,
            'wrong_locations': list(wrong_locations),
            'length_errors': list(length_errors),
            'summary': smart_summary,
            'accuracy': accuracy,
        }

        # اعرض التقرير بالنافذة الأنيقة
        self.show_error_report()

    def show_error_report(self):
        """نافذة تقرير أخطاء أنيقة (بنفس ستايل الواجهة)"""
        if not hasattr(self, 'last_report') or self.last_report is None:
            if HAS_CTK:
                messagebox.showinfo(ar("تقرير الأخطاء"), ar("لا يوجد تقرير بعد. شغّل التحليل أولاً."))
            else:
                messagebox.showinfo("تقرير الأخطاء", "لا يوجد تقرير بعد. شغّل التحليل أولاً.")
            return

        rep = self.last_report

        # في حال عدم توفر customtkinter، استخدم messagebox عادي
        if not HAS_CTK:
            self._show_report_classic(rep)
            return

        # ===== نافذة أنيقة بـ customtkinter =====
        win = ctk.CTkToplevel(self.root)
        win.title("تقرير الأخطاء")
        win.geometry("560x640")
        win.configure(fg_color=COL_BG)
        win.transient(self.root)
        # اجعلها فوق النافذة الرئيسية
        win.after(100, win.lift)

        # ----- رأس النافذة -----
        head = ctk.CTkFrame(win, fg_color=COL_CARD, corner_radius=18)
        head.pack(fill="x", padx=18, pady=(18, 10))

        if rep['weak']:
            icon_col, title_txt = ICON_YELLOW, "تنبيه: المطابقة ضعيفة"
        elif rep['n_total'] > 0:
            icon_col, title_txt = COL_ACCENT, f"تم رصد {rep['n_total']} خطأ"
        else:
            icon_col, title_txt = ICON_GREEN, "الرسمة صحيحة"

        circle = ctk.CTkFrame(head, fg_color=COL_CARD2, corner_radius=28, width=56, height=56)
        circle.pack(side="right", padx=(10, 16), pady=14); circle.pack_propagate(False)
        ctk.CTkLabel(circle, text="◉", font=("Segoe UI", 26, "bold"),
                     text_color=icon_col).pack(expand=True)

        head_txt = ctk.CTkFrame(head, fg_color="transparent")
        head_txt.pack(side="right", pady=14)
        ctk.CTkLabel(head_txt, text=ar(title_txt), font=("Segoe UI", 18, "bold"),
                     text_color=COL_TEXT).pack(anchor="e")
        acc = rep.get('accuracy', None)
        sub = f"درجة التطابق SSIM = {rep['ssim']:.2f}"
        if acc is not None and not rep['weak']:
            sub += f"   •   دقة الرسمة المقدّرة {acc}%"
        ctk.CTkLabel(head_txt, text=ar(sub),
                     font=("Segoe UI", 12), text_color=COL_MUTED).pack(anchor="e")

        # ----- جسم التقرير (قابل للتمرير) -----
        body = ctk.CTkScrollableFrame(win, fg_color=COL_CARD, corner_radius=18)
        body.pack(fill="both", expand=True, padx=18, pady=(0, 10))

        # بطاقة الخلاصة الذكية (يولّدها النظام الخبير)
        if not rep['weak'] and rep.get('summary'):
            sum_card = ctk.CTkFrame(body, fg_color="#efeaff", corner_radius=14)
            sum_card.pack(fill="x", padx=10, pady=(10, 6))
            ctk.CTkLabel(sum_card, text=ar("الخلاصة الذكية"),
                         font=("Segoe UI", 13, "bold"), text_color=COL_ACCENT).pack(
                         anchor="e", padx=14, pady=(10, 2))
            ctk.CTkLabel(sum_card, text=ar(rep['summary']),
                         font=("Segoe UI", 12.5), text_color=COL_TEXT,
                         justify="right", wraplength=440).pack(
                         anchor="e", padx=14, pady=(0, 10))

        if rep['weak']:
            msg = ("الرسمة المدخلة لا تطابق بدقة أي صورة في قاعدة البيانات.\n\n"
                   "الأسباب المحتملة:\n"
                   "• الشكل غير موجود في قاعدة البيانات\n"
                   "• الرسمة مرسومة بزاوية أو منظور مختلف\n"
                   "• اختلاف كبير في الحجم أو الموضع\n\n"
                   "النتائج قد تكون غير دقيقة. أضف الصورة الصحيحة "
                   "المطابقة لهذا الشكل إلى قاعدة البيانات.")
            ctk.CTkLabel(body, text=ar(msg), font=("Segoe UI", 13),
                         text_color=COL_TEXT, justify="right", wraplength=470).pack(
                         anchor="e", padx=16, pady=16)

        elif rep['n_total'] > 0:
            errors = rep['wrong_locations'] + rep['length_errors']
            sev_colors = {"حرجة": "#ef4444", "متوسطة": "#f59e0b", "بسيطة": "#eab308"}
            for i, loc in enumerate(errors[:20], 1):
                # بطاقة لكل خطأ
                card = ctk.CTkFrame(body, fg_color=COL_CARD2, corner_radius=14)
                card.pack(fill="x", padx=10, pady=6)
                # رقم الخطأ بحبة دائرية
                num = ctk.CTkFrame(card, fg_color=COL_ACCENT, corner_radius=16, width=32, height=32)
                num.pack(side="right", padx=(10, 12), pady=12); num.pack_propagate(False)
                ctk.CTkLabel(num, text=str(i), font=("Segoe UI", 13, "bold"),
                             text_color=COL_WHITE).pack(expand=True)
                # المحتوى: شارة الخطورة + نص الخطأ
                content = ctk.CTkFrame(card, fg_color="transparent")
                content.pack(side="right", padx=(0, 6), pady=10, fill="x", expand=True)
                sev = loc.get('severity_label', '')
                if sev:
                    sev_chip = ctk.CTkFrame(content, fg_color=sev_colors.get(sev, COL_MUTED),
                                            corner_radius=10)
                    sev_chip.pack(anchor="e", pady=(0, 4))
                    ctk.CTkLabel(sev_chip, text=ar(f"خطورة {sev}"),
                                 font=("Segoe UI", 10.5, "bold"), text_color="white").pack(
                                 padx=10, pady=2)
                ctk.CTkLabel(content, text=ar(loc.get('short_desc', loc.get('ai_description', ''))),
                             font=("Segoe UI", 13, "bold"), text_color=COL_TEXT,
                             justify="right", wraplength=400).pack(anchor="e")
                # سطر التوصية المنفصل (أصغر وبلون مميز)
                rec = loc.get('recommendation', '')
                if rec:
                    ctk.CTkLabel(content, text=ar(f"↳ التوصية: {rec}"),
                                 font=("Segoe UI", 11), text_color=COL_ACCENT,
                                 justify="right", wraplength=390).pack(anchor="e", pady=(3, 0))
        else:
            ctk.CTkLabel(body, text=ar("ممتاز! الرسمة صحيحة ومطابقة للأصل تماماً."),
                         font=("Segoe UI", 15, "bold"), text_color=ICON_GREEN,
                         justify="right", wraplength=470).pack(anchor="e", padx=16, pady=30)

        # ----- زر الإغلاق -----
        ctk.CTkButton(win, text=ar("إغلاق"), width=120, height=42,
                      font=("Segoe UI", 13, "bold"), corner_radius=21,
                      fg_color=COL_PILL, hover_color="#2a2d45", text_color=COL_WHITE,
                      command=win.destroy).pack(pady=(0, 16))

    def _show_report_classic(self, rep):
        """عرض التقرير بـ messagebox (عند غياب customtkinter)"""
        if rep['weak']:
            msg = (f"⚠️ المطابقة ضعيفة (SSIM = {rep['ssim']:.2f})\n\n"
                   "الرسمة لا تطابق بدقة أي صورة في قاعدة البيانات.\n"
                   "أضف الصورة الصحيحة المطابقة لهذا الشكل.")
            messagebox.showwarning("جودة المطابقة منخفضة", msg)
        elif rep['n_total'] > 0:
            details = f"🔍 تم رصد {rep['n_total']} خطأ (SSIM = {rep['ssim']:.2f})\n"
            if rep.get('summary'):
                details += "═" * 45 + "\n"
                details += "الخلاصة الذكية:\n" + rep['summary'] + "\n"
            details += "═" * 45 + "\n\n"
            counter = 1
            for loc in (rep['wrong_locations'] + rep['length_errors'])[:20]:
                sev = loc.get('severity_label', '')
                tag = f"[خطورة {sev}] " if sev else ""
                details += f"{counter}. {tag}{loc.get('ai_description', '')}\n\n"
                counter += 1
            messagebox.showinfo("تقرير الأخطاء", details)
        else:
            messagebox.showinfo("تقرير الأخطاء",
                                f"✓ ممتاز! الرسمة صحيحة.\n\nSSIM = {rep['ssim']:.2f}")

    def save_result(self):
        if self.fig is None:
            messagebox.showwarning("Warning", "Run completion first!"); return
        path = filedialog.asksaveasfilename(defaultextension=".png",
                                             filetypes=[("PNG", "*.png")],
                                             initialfile="result.png")
        if path:
            self.fig.savefig(path, dpi=150, facecolor=COL_CARD, bbox_inches='tight')
            self.status.configure(text=f"Saved: {os.path.basename(path)}")


if __name__ == '__main__':
    if HAS_CTK:
        root = ctk.CTk()
    else:
        root = tk.Tk()
    app = App(root)
    root.mainloop()
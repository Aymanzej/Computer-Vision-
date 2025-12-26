import cv2
import numpy as np
import pytesseract
import os
import sys

# Add scripts directory to path if needed (though it should be reachable from root)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from scripts.warping import redresser_document
from scripts.ocr import segmenter_et_lire

def analyze_image(image_path):
    print(f"--- Analyzing Image: {image_path} ---")
    
    # 1. Perspective and Inclination Correction (Warping)
    print("\n[1] Perspective Correction...")
    warped, M, screenCnt = redresser_document(image_path, return_details=True)
    
    if warped is None:
        print("Error: Could not process image for warping.")
        return

    # Calculate Perspective Effect (e.g., determinant or norm of M, or area ratio)
    # A simple metric is the ratio of the original contour area to the bounding box of that contour
    # Or simply printing M.
    print(f"    Transformation Matrix M:\n{M}")
    
    perspective_score = "N/A"
    if screenCnt is not None:
        area_quad = cv2.contourArea(screenCnt)
        rect = cv2.boundingRect(screenCnt)
        area_bbox = rect[2] * rect[3]
        perspective_score = f"{area_quad / area_bbox:.4f} (Area Ratio: Contour/BBox)"
        print(f"    Perspective Distortion Score (Area Ratio): {perspective_score}")
        print("    (Lower value < 1.0 implies more perspective distortion)")

    # Save warped image for debug
    warped_path = "debug_warped_test.png"
    cv2.imwrite(warped_path, warped)
    print(f"    Warped image saved to: {warped_path}")

    # 2. Orientation/Inclination Detection (OSD)
    print("\n[2] Orientation and Script Detection (OSD)...")
    try:
        # Pytesseract expects RGB
        warped_rgb = cv2.cvtColor(warped, cv2.COLOR_BGR2RGB)
        osd = pytesseract.image_to_osd(warped_rgb)
        print("    OSD Results:")
        for line in osd.splitlines():
            if line.strip():
                print(f"      {line}")
    except Exception as e:
        print(f"    Warning: OSD failed (image might be too clean or too little text). Error: {e}")

    # 3. Curvature Estimation
    print("\n[3] Curvature Estimation...")
    print("    [NOTE] Cylindrical curvature correction is not implemented in the current pipeline.")
    print("    Visual inspection of text baselines in the warped image is recommended.")

    # 4. OCR text extraction
    print("\n[4] Text Extraction (OCR)...")
    text, img_annotated = segmenter_et_lire(warped_path)
    
    print("\n    --- Extracted Text Start ---")
    print(text)
    print("    --- Extracted Text End ---")
    
    # Save results
    annotated_path = "debug_annotated_test.png"
    cv2.imwrite(annotated_path, img_annotated)
    print(f"\n    Annotated image with text boxes saved to: {annotated_path}")

if __name__ == "__main__":
    image_path = r"C:/Users/ZEJLI/.gemini/antigravity/brain/4fd3fed0-86fc-4e77-8378-0143bb503e3d/uploaded_image_1766583462019.png"
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
    
    if not os.path.exists(image_path):
        print(f"Error: File not found at {image_path}")
    else:
        analyze_image(image_path)

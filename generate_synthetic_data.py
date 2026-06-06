import os
import random
import numpy as np
import cv2
from config import MOCK_DATA_DIR, CLASS_NAMES
from logger import get_logger

logger = get_logger("synthetic_data")

def generate_mock_mri(class_name, img_size=(224, 224)):
    """
    Generates a synthetic MRI brain scan image.
    - Base structure: oval skull and brain tissue with ventricles.
    - Class-specific alterations:
        * 'notumor': Normal brain.
        * 'glioma': Large, fuzzy, irregular tumor inside the brain tissue.
        * 'meningioma': Circular, bright tumor attached to the outer edge (meninges).
        * 'pituitary': Small, bright tumor at the base (bottom center).
    """
    # Create black canvas
    img = np.zeros((*img_size, 3), dtype=np.uint8)
    h, w = img_size
    center_x, center_y = w // 2, h // 2
    
    # 1. Draw Skull (gray outer ellipse)
    skull_axes = (int(w * 0.42), int(h * 0.45))
    cv2.ellipse(img, (center_x, center_y), skull_axes, 0, 0, 360, (40, 40, 40), -1)
    cv2.ellipse(img, (center_x, center_y), skull_axes, 0, 0, 360, (180, 180, 180), 2)
    
    # 2. Draw Brain Matter (darker gray, slightly smaller ellipse)
    brain_axes = (int(w * 0.38), int(h * 0.41))
    cv2.ellipse(img, (center_x, center_y), brain_axes, 0, 0, 360, (70, 70, 70), -1)
    
    # 3. Draw Ventricles (dark butterfly shape in the center)
    v_offset = int(h * 0.05)
    cv2.ellipse(img, (center_x - 15, center_y - v_offset), (10, 25), -15, 0, 360, (25, 25, 25), -1)
    cv2.ellipse(img, (center_x + 15, center_y - v_offset), (10, 25), 15, 0, 360, (25, 25, 25), -1)
    
    # 4. Add tumor based on the class
    if class_name == "glioma":
        # Large, irregular, infiltrative tumor in cerebral hemisphere
        t_center = (center_x + random.choice([-30, 30]), center_y - random.randint(10, 50))
        # Draw irregular shape using polygon
        num_pts = 12
        pts = []
        radius = random.randint(22, 35)
        for i in range(num_pts):
            angle = i * (2 * np.pi / num_pts)
            r = radius + random.randint(-8, 8)
            x = int(t_center[0] + r * np.cos(angle))
            y = int(t_center[1] + r * np.sin(angle))
            pts.append([x, y])
        pts = np.array(pts, np.int32).reshape((-1, 1, 2))
        
        # Infiltrative tumor area
        cv2.fillPoly(img, [pts], (190, 190, 190))
        # Add necrotic center
        cv2.circle(img, t_center, int(radius * 0.4), (90, 90, 90), -1)
        # Edema ring around it
        cv2.polylines(img, [pts], True, (230, 230, 230), 2)
        
    elif class_name == "meningioma":
        # Sharp, bright circular tumor near the skull edge
        angle = random.choice([45, 135, 225, 315])
        rad_angle = np.deg2rad(angle)
        # Position it right on the edge of the brain matter
        t_x = int(center_x + brain_axes[0] * np.cos(rad_angle) * 0.85)
        t_y = int(center_y + brain_axes[1] * np.sin(rad_angle) * 0.85)
        t_center = (t_x, t_y)
        t_radius = random.randint(15, 22)
        
        # Bright dural-tail tumor
        cv2.circle(img, t_center, t_radius, (210, 210, 210), -1)
        cv2.circle(img, t_center, t_radius, (255, 255, 255), 1)
        
    elif class_name == "pituitary":
        # Small, bright circular tumor at sella turcica (base of brain, bottom center)
        t_center = (center_x, center_y + int(brain_axes[1] * 0.75))
        t_radius = random.randint(10, 15)
        
        # Concentric bright circles
        cv2.circle(img, t_center, t_radius, (230, 230, 230), -1)
        cv2.circle(img, t_center, int(t_radius * 0.6), (255, 255, 255), -1)
        
    elif class_name == "notumor":
        # Normal scan, no tumor additions
        pass
        
    # 5. Add MRI texture and noise
    # Add Gaussian noise
    noise = np.random.normal(0, 8, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    
    # 6. Apply slight blur to simulate scanning artifacts and smooth transitions
    img = cv2.GaussianBlur(img, (3, 3), 0)
    
    return img

def create_dataset(num_train_per_class=50, num_val_per_class=10):
    """Generates the folders and mock images for training and validation."""
    logger.info("Starting synthetic dataset generation...")
    
    splits = {
        "train": num_train_per_class,
        "val": num_val_per_class
    }
    
    for split, count in splits.items():
        split_dir = os.path.join(MOCK_DATA_DIR, split)
        for class_name in CLASS_NAMES:
            class_dir = os.path.join(split_dir, class_name)
            os.makedirs(class_dir, exist_ok=True)
            
            logger.info("Generating %d images for %s/%s...", count, split, class_name)
            for i in range(count):
                img = generate_mock_mri(class_name)
                img_name = f"{class_name}_{i:03d}.png"
                img_path = os.path.join(class_dir, img_name)
                # Save as BGR since cv2.imwrite expects BGR, and generate_mock_mri drew in RGB order
                cv2.imwrite(img_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
                
    logger.info("Synthetic dataset generation completed successfully at: %s", MOCK_DATA_DIR)

if __name__ == "__main__":
    create_dataset()

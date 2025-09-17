import cv2
import torch
import clip
import numpy as np
from PIL import Image
import requests
import os
import winsound
import time
import threading
import csv
from torchvision.transforms import Compose, Resize, ToTensor, Normalize

# --- Constants ---
IMAGENET_LABELS_URL = "https://raw.githubusercontent.com/anishathalye/imagenet-simple-labels/master/imagenet-simple-labels.json"
IMAGENET_LABELS_PATH = "imagenet_classes.txt"
SAFE_DISTANCE = 0.20
BEEP_FREQ = 1000
BEEP_DUR = 500

# Initialize CSV file
if not os.path.exists('results.csv'):
    with open('results.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Class Name', 'Confidence', 'Distance'])

# --- Beep Controller Class ---
class BeepController:
    def __init__(self):
        self.beeping = False
        self.stop_event = threading.Event()
        self.thread = None

    def start_beep(self):
        if not self.beeping:
            self.beeping = True
            self.stop_event.clear()
            self.thread = threading.Thread(target=self._beep_loop)
            self.thread.start()

    def stop_beep(self):
        if self.beeping:
            self.beeping = False
            self.stop_event.set()
            self.thread.join()

    def _beep_loop(self):
        while not self.stop_event.is_set():
            winsound.Beep(BEEP_FREQ, BEEP_DUR)
            time.sleep(BEEP_DUR/1000 * 0.9)

# --- Download ImageNet Labels if missing ---
if not os.path.exists(IMAGENET_LABELS_PATH):
    print("Downloading ImageNet labels...")
    try:
        response = requests.get(IMAGENET_LABELS_URL)
        with open(IMAGENET_LABELS_PATH, 'w') as f:
            f.write(response.text)
        print("Download completed!")
    except Exception as e:
        print(f"Error downloading labels: {e}")
        imagenet_labels = ["object", "thing", "item"]
        with open(IMAGENET_LABELS_PATH, 'w') as f:
            f.write("\n".join(imagenet_labels))

# --- Camera Management Functions ---
def get_available_cameras(max_check=5):
    available = []
    for i in range(max_check):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            available.append(i)
            cap.release()
    return available

def switch_camera(current_idx, available_cams):
    new_idx = (current_idx + 1) % len(available_cams)
    print(f"Switching to camera {available_cams[new_idx]}")
    return new_idx

# --- Depth Estimation Initialization ---
def initialize_depth_model(device):
    midas = torch.hub.load('intel-isl/MiDaS', 'MiDaS_small')
    midas.to(device)
    midas.eval()
    return midas, Compose([
        Resize(384),
        ToTensor(),
        Normalize(mean=[0.485, 0.456, 0.406], 
                 std=[0.229, 0.224, 0.225]),
    ])

# --- Main Detection System ---
def load_labels():
    original_labels = ["person", "finger", "thumb", "phone", "pen", "cup",
                      "glasses", "cube", "bottle", "earbuds", "human"]
    with open(IMAGENET_LABELS_PATH) as f:
        imagenet_labels = [line.strip().strip('"') for line in f if line.strip()]
    return original_labels, imagenet_labels

def initialize_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load("ViT-B/32", device=device)
    return model, preprocess, device

def main():
    original_labels, imagenet_labels = load_labels()
    model, preprocess, device = initialize_model()
    midas, depth_transform = initialize_depth_model(device)
    beeper = BeepController()
    
    all_labels = original_labels + imagenet_labels
    text_tokens = clip.tokenize([f"a photo of a {label}" for label in all_labels]).to(device)
    with torch.no_grad():
        text_features = model.encode_text(text_tokens)
        text_features /= text_features.norm(dim=-1, keepdim=True)

    available_cams = get_available_cameras()
    if not available_cams:
        print("No cameras found!")
        return
    current_cam_idx = 0
    cap = cv2.VideoCapture(available_cams[current_cam_idx])
    
    KNOWN_THRESHOLD = 0.5
    NEW_THRESHOLD = 0.85
    active_labels = original_labels.copy()

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        # Depth processing
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_frame)
        
        depth_input = depth_transform(pil_image).unsqueeze(0).to(device)
        with torch.no_grad():
            depth_pred = midas(depth_input)
            depth_pred = torch.nn.functional.interpolate(
                depth_pred.unsqueeze(1),
                size=frame.shape[:2],
                mode="bicubic",
                align_corners=False
            ).squeeze()
        
        depth_map = depth_pred.cpu().numpy()
        depth_map = cv2.normalize(depth_map, None, 0, 1, cv2.NORM_MINMAX)
        
        h, w = depth_map.shape
        center_region = depth_map[h//4:3*h//4, w//4:3*w//4]
        proximity = np.median(center_region)

        if proximity < SAFE_DISTANCE:
            beeper.start_beep()
        else:
            beeper.stop_beep()

        # Object detection
        image_input = preprocess(pil_image).unsqueeze(0).to(device)
        with torch.no_grad():
            image_features = model.encode_image(image_input)
            image_features /= image_features.norm(dim=-1, keepdim=True)

        logit_scale = model.logit_scale.exp()
        logits_per_image = logit_scale * image_features @ text_features.T
        similarity = logits_per_image.softmax(dim=-1)
        values, indices = similarity[0].topk(5)
        
        best_label = all_labels[indices[0].item()]
        best_confidence = values[0].item()

        # CSV Logging
        with open('results.csv', 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([best_label, best_confidence, proximity])

        if best_confidence > NEW_THRESHOLD and best_label not in active_labels:
            active_labels.append(best_label)
            print(f"Discovered: {best_label} ({best_confidence:.2f})")

        # Display
        display_text = f"{best_label} ({best_confidence:.2f}) | Prox: {proximity:.2f}"
        if best_label not in original_labels and best_label in active_labels:
            display_text += " [NEW]"
        if proximity < SAFE_DISTANCE:
            display_text += " !CLOSE!"
        
        text_color = (0, 255, 0)
        if proximity < SAFE_DISTANCE:
            text_color = (0, 0, 255)
        
        cv2.putText(frame, display_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, text_color, 2)
        cv2.imshow('Smart Object Discovery', frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            beeper.stop_beep()
            break
        elif key == ord('c'):
            current_cam_idx = switch_camera(current_cam_idx, available_cams)
            cap.release()
            cap = cv2.VideoCapture(available_cams[current_cam_idx])

    cap.release()
    cv2.destroyAllWindows()
    print("\nFinal object library:", active_labels)

if __name__ == "__main__":
    main()
import cv2
import mediapipe as mp
import pyautogui
import math
import time
import sys
import os
import ctypes
from collections import deque

def resource_path(relative_path):
    """ Get absolute path to resource, works for dev and for PyInstaller """
    try:
        # PyInstaller creates a temp folder and stores path in _MEIPASS
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)

def main():
    pyautogui.FAILSAFE = True
    pyautogui.PAUSE = 0
    screen_width, screen_height = pyautogui.size()

    # -------------------------------------------------------------------------
    # 1. Initialize Modern MediaPipe Tasks API
    # -------------------------------------------------------------------------
    # Note: Using the Tasks API completely avoids the missing 'mediapipe.python.solutions'
    # error in PyInstaller, as it natively bundles the standard vision pipelines.
    model_path = resource_path('hand_landmarker.task')
    
    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=VisionRunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.7,
        min_tracking_confidence=0.7
    )

    cap = cv2.VideoCapture(0)
    
    smooth_frames_count = 5
    loc_x_history = deque(maxlen=smooth_frames_count)
    loc_y_history = deque(maxlen=smooth_frames_count)

    click_threshold = 18
    last_click_time = 0
    debounce_delay = 0.25

    print("Starting webcam... Press 'q' in the video window to quit.")

    cv2.namedWindow("Hand Tracker Mouse Control")
    phys_click_state = {"clicked": False, "x": 0, "y": 0, "w": 0, "h": 0}
    
    def mouse_callback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            bx, by, bw, bh = phys_click_state["x"], phys_click_state["y"], phys_click_state["w"], phys_click_state["h"]
            if bx < x < bx + bw and by < y < by + bh:
                phys_click_state["clicked"] = True
                
    cv2.setMouseCallback("Hand Tracker Mouse Control", mouse_callback)

    with HandLandmarker.create_from_options(options) as landmarker:
        while True:
            success, img = cap.read()
            if not success:
               break

            # Flip horizontal
            img = cv2.flip(img, 1)
            frame_height, frame_width, _ = img.shape
            
            box_margin_x = int(frame_width * 0.05)
            box_margin_y = int(frame_height * 0.20)
            box_width = frame_width - 2 * box_margin_x
            box_height = frame_height - 2 * box_margin_y

            cv2.rectangle(img, (box_margin_x, box_margin_y), 
                          (frame_width - box_margin_x, frame_height - box_margin_y), 
                          (255, 0, 255), 2)
                          
            # Draw visual "EXIT" button at the bottom center
            button_w, button_h = 120, 50
            button_x = (frame_width // 2) - (button_w // 2)
            button_y = frame_height - button_h - 10
            cv2.rectangle(img, (button_x, button_y), (button_x + button_w, button_y + button_h), (0, 0, 200), cv2.FILLED)
            cv2.putText(img, "EXIT", (button_x + 25, button_y + 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 3)
            
            # Sync button state for physical mouse callback
            phys_click_state["x"], phys_click_state["y"] = button_x, button_y
            phys_click_state["w"], phys_click_state["h"] = button_w, button_h
            
            if phys_click_state["clicked"]:
                print("Exit triggered! Shutting down...")
                break

            # Convert to MediaPipe image format
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
            
            # Detect
            results = landmarker.detect(mp_image)

            if results.hand_landmarks:
                for hand_landmarks in results.hand_landmarks:
                    # Index is 8, Thumb is 4 in the landmark array
                    index_tip = hand_landmarks[8]
                    thumb_tip = hand_landmarks[4]
                    middle_tip = hand_landmarks[12]
                    
                    ix, iy = int(index_tip.x * frame_width), int(index_tip.y * frame_height)
                    tx, ty = int(thumb_tip.x * frame_width), int(thumb_tip.y * frame_height)
                    mx, my = int(middle_tip.x * frame_width), int(middle_tip.y * frame_height)
                    
                    # Manual draw instead of drawing_utils to drop old python dependencies
                    cv2.circle(img, (ix, iy), 10, (0, 255, 255), cv2.FILLED)
                    cv2.circle(img, (tx, ty), 10, (0, 255, 255), cv2.FILLED)
                    cv2.circle(img, (mx, my), 10, (0, 255, 255), cv2.FILLED)
                    
                    clamped_x = max(box_margin_x, min(ix, frame_width - box_margin_x))
                    clamped_y = max(box_margin_y, min(iy, frame_height - box_margin_y))
                    
                    percent_x = (clamped_x - box_margin_x) / box_width
                    percent_y = (clamped_y - box_margin_y) / box_height
                    
                    target_x = percent_x * screen_width
                    target_y = percent_y * screen_height
                    
                    loc_x_history.append(target_x)
                    loc_y_history.append(target_y)
                    
                    smooth_x = int(sum(loc_x_history) / len(loc_x_history))
                    smooth_y = int(sum(loc_y_history) / len(loc_y_history))
                    
                    try:
                        pyautogui.moveTo(smooth_x, smooth_y)
                    except pyautogui.FailSafeException:
                        pass

                    distance = math.hypot(tx - ix, ty - iy)
                    middle_distance = math.hypot(tx - mx, ty - my)
                    cv2.line(img, (ix, iy), (tx, ty), (255, 255, 0), 2)
                    cv2.line(img, (mx, my), (tx, ty), (0, 255, 255), 2)
                    
                    if distance < click_threshold and distance <= middle_distance:
                        current_time = time.time()
                        if current_time - last_click_time > debounce_delay:
                            # Check if gesture click is inside the visual Exit Button area
                            if button_x < ix < button_x + button_w and button_y < iy < button_y + button_h:
                                print("Exit gesture recognized!")
                                phys_click_state["clicked"] = True
                                
                            try:
                                pyautogui.click()
                            except pyautogui.FailSafeException:
                                pass
                            last_click_time = current_time
                            cv2.circle(img, (ix, iy), 15, (0, 0, 255), cv2.FILLED)
                    elif middle_distance < click_threshold and middle_distance < distance:
                        current_time = time.time()
                        if current_time - last_click_time > debounce_delay:
                            if button_x < mx < button_x + button_w and button_y < my < button_y + button_h:
                                print("Exit gesture recognized!")
                                phys_click_state["clicked"] = True
                            try:
                                pyautogui.doubleClick()
                            except pyautogui.FailSafeException:
                                pass
                            last_click_time = current_time
                            cv2.circle(img, (mx, my), 15, (0, 0, 255), cv2.FILLED)

            cv2.imshow("Hand Tracker Mouse Control", img)
            
            # Auto-minimize if the window loses focus (e.g., clicking on another desktop or app)
            if sys.platform == 'win32':
                try:
                    hwnd = ctypes.windll.user32.FindWindowW(None, "Hand Tracker Mouse Control")
                    if hwnd:
                        fg_hwnd = ctypes.windll.user32.GetForegroundWindow()
                        if fg_hwnd != hwnd and fg_hwnd != 0:
                            if not ctypes.windll.user32.IsIconic(hwnd):
                                ctypes.windll.user32.ShowWindow(hwnd, 6) # SW_MINIMIZE
                except Exception:
                    pass
            
            # Allow quit via 'q' key or by clicking the native window 'X' button
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            if cv2.getWindowProperty("Hand Tracker Mouse Control", cv2.WND_PROP_VISIBLE) < 1:
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

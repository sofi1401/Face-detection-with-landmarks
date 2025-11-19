import cv2
import mediapipe as mp
import time

def face_recognition_system():
    
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print(" ❌ Cannot open webcam")
        return

    # Create resizable full-screen window
    window_name = "FACE RECOGNITION SYSTEM"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    
    # MediaPipe face detection (bounding boxes)
    mp_face_detection = mp.solutions.face_detection
    face_detection = mp_face_detection.FaceDetection(
        model_selection=1,
        min_detection_confidence=0.5
    )

    # MediaPipe face mesh (landmarks)
    mp_face_mesh = mp.solutions.face_mesh
    mp_drawing = mp.solutions.drawing_utils
    mp_styles = mp.solutions.drawing_styles
    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=5,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    show_mesh = True
    screenshot_count = 0
    fps_counter = 0
    start_time = time.time()

    print("Controls: 'q' to quit, 'c' to toggle mesh, 's' to save")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to read frame")
            break

        # Mirror and convert to RGB
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Face detection
        dets = face_detection.process(rgb).detections or []
        for det in dets:
            bbox = det.location_data.relative_bounding_box
            h, w, _ = frame.shape
            x1 = int(bbox.xmin * w)
            y1 = int(bbox.ymin * h)
            x2 = x1 + int(bbox.width * w)
            y2 = y1 + int(bbox.height * h)
            # Draw bounding box and label
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, "Face", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        # Face mesh (landmarks)
        mesh_results = face_mesh.process(rgb).multi_face_landmarks or []
        if show_mesh:
            for lm in mesh_results:
                mp_drawing.draw_landmarks(
                    image=frame,
                    landmark_list=lm,
                    connections=mp_face_mesh.FACEMESH_TESSELATION,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_styles.get_default_face_mesh_tesselation_style()
                )
                mp_drawing.draw_landmarks(
                    image=frame,
                    landmark_list=lm,
                    connections=mp_face_mesh.FACEMESH_CONTOURS,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_styles.get_default_face_mesh_contours_style()
                )
                mp_drawing.draw_landmarks(
                    image=frame,
                    landmark_list=lm,
                    connections=mp_face_mesh.FACEMESH_IRISES,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_styles.get_default_face_mesh_iris_connections_style()
                )

        # Compute and overlay counts and FPS
        num_faces = len(dets)
        num_landmarks = num_faces * 468

        fps_counter += 1
        elapsed = time.time() - start_time
        if elapsed >= 1:
            fps = fps_counter / elapsed
            fps_counter = 0
            start_time = time.time()
        else:
            fps = fps_counter / (elapsed + 1e-6)

        cv2.putText(frame, f"Faces: {num_faces}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
        cv2.putText(frame, f"Landmarks: {num_landmarks}", (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

        # Display the frame
        cv2.imshow(window_name, frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break
        elif key == ord('c'):
            show_mesh = not show_mesh
        elif key == ord('s'):
            screenshot_count += 1
            filename = f"screenshot_{screenshot_count}.jpg"
            cv2.imwrite(filename, frame)
            print(f"Saved {filename}")

    cap.release()
    cv2.destroyAllWindows()
    print("Webcam closed!")

if __name__ == "__main__":
    face_recognition_system()

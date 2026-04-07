import os
import time
import argparse
from datetime import datetime

import cv2
import numpy as np
import mediapipe as mp

# 90 ISL sign names matching the repo label set
SIGN_NAMES = [
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
    'A', 'Alright', 'Animal', 'B', 'Beautiful', 'Bed', 'Bedroom', 'Bird', 'Black', 'Blind',
    'C', 'Cat', 'Chair', 'Colour', 'Cow', 'D', 'Daughter', 'Deaf', 'Dog', 'Door', 'Dream',
    'E', 'F', 'Father', 'Fish', 'Friday', 'G', 'Good Morning', 'Good night', 'Grey',
    'H', 'Happy', 'He', 'Hello', 'Horse', 'How are you', 'I', 'It',
    'J', 'K', 'L', 'Loud', 'M', 'Monday', 'Mother', 'Mouse',
    'N', 'O', 'Orange', 'P', 'Parent', 'Pink', 'Pleased',
    'Q', 'Quiet', 'R', 'S', 'Sad', 'Saturday', 'She', 'Son', 'Sunday',
    'T', 'Table', 'Thank you', 'Thursday', 'Today', 'Tuesday',
    'U', 'Ugly', 'V', 'W', 'Wednesday', 'White', 'Window',
    'X', 'Y', 'You', 'Z'
]

DEFAULT_OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'numpy')

mp_hands = mp.solutions.hands

# ─────────────────────────────────────────────────────────────────
# VECTOR LAYOUT (per frame):
#
#   Each hand contributes 63 values = 21 landmarks × 3 (x,y,z)
#   BUT landmarks are stored WRIST-RELATIVE (landmark - wrist)
#   so only the hand SHAPE is in these 63 values.
#
#   ADDITIONALLY we store the raw wrist positions:
#       wrist_left  (3 floats: x, y, z  in camera-normalised space)
#       wrist_right (3 floats: x, y, z  in camera-normalised space)
#
#   Total per frame: 63 + 63 + 3 + 3 = 132
#
#   Index map:
#       [0:63]    left  hand shape  (wrist-relative landmarks)
#       [63:126]  right hand shape  (wrist-relative landmarks)
#       [126:129] left  wrist root  (absolute camera-space position)
#       [129:132] right wrist root  (absolute camera-space position)
#
# WHY THIS MATTERS:
#   The avatar renderer uses the wrist roots to POSITION the hands
#   in 3-D space, so movements (up/down, together, pointing to head)
#   are preserved.  The shape block drives the finger joints.
#   Storing them separately means neither is accidentally zeroed out.
# ─────────────────────────────────────────────────────────────────
FRAME_DIM = 132   # 63+63+3+3


def extract_keypoints_from_hands(results):
    """
    Return a 132-length vector with:
      - wrist-relative landmarks for each hand (shape only)
      - absolute wrist root positions (for avatar hand placement)

    Hand assignment: always put LEFT hand in [0:63] / [126:129]
                                   RIGHT hand in [63:126] / [129:132]
    If a hand is missing, its slots are zeros.
    """
    left_shape  = np.zeros(63, dtype=np.float32)
    right_shape = np.zeros(63, dtype=np.float32)
    left_root   = np.zeros(3,  dtype=np.float32)
    right_root  = np.zeros(3,  dtype=np.float32)

    if not results.multi_hand_landmarks:
        return None  # no hands at all — caller will skip frame

    for hand_landmarks, handedness in zip(
        results.multi_hand_landmarks,
        results.multi_handedness
    ):
        label = handedness.classification[0].label  # 'Left' or 'Right'

        # Wrist is landmark 0
        wrist = hand_landmarks.landmark[0]
        root = np.array([wrist.x, wrist.y, wrist.z], dtype=np.float32)

        # Build wrist-relative shape vector
        shape = []
        for lm in hand_landmarks.landmark:
            shape.extend([lm.x - wrist.x,
                           lm.y - wrist.y,
                           lm.z - wrist.z])
        shape = np.array(shape, dtype=np.float32)  # length 63

        # MediaPipe labels from the camera's perspective are MIRRORED
        # (after cv2.flip). 'Left' in MediaPipe = viewer's left = signer's right.
        # Adjust if your renderer uses signer-perspective.
        if label == 'Left':
            left_shape = shape
            left_root  = root
        else:
            right_shape = shape
            right_root  = root

    return np.concatenate([left_shape, right_shape, left_root, right_root])


def ensure_dir(path):
    if not os.path.isdir(path):
        os.makedirs(path, exist_ok=True)


def save_sequence(sign_name, sequence, output_dir):
    safe_name = sign_name.replace(' ', '_')
    sign_dir = os.path.join(output_dir, safe_name)
    ensure_dir(sign_dir)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = f'{safe_name}_{timestamp}.npy'
    path = os.path.join(sign_dir, filename)
    np.save(path, sequence)
    return path


def capture_sequence(sign_name, output_dir, frames=30):
    ensure_dir(output_dir)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError('Could not open webcam. Check your camera settings.')

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6
    ) as hands:
        print(f'Prepare to record sign: {sign_name}')
        print('Press [s] to start recording, [q] to quit.')

        while True:
            ret, frame = cap.read()
            if not ret:
                raise RuntimeError('Camera frame not available.')

            frame = cv2.flip(frame, 1)
            display = frame.copy()
            cv2.putText(display, f'Sign: {sign_name}', (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(display, 'Press s to record, q to quit', (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow('Record ISL Sign', display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                cap.release()
                cv2.destroyAllWindows()
                return None
            if key == ord('s'):
                break

        print('Recording will start in 2 seconds. Hold the sign clearly.')
        time.sleep(2)

        sequence = []
        frame_count = 0

        while frame_count < frames:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(image_rgb)
            keypoints = extract_keypoints_from_hands(results)

            if keypoints is not None:
                sequence.append(keypoints)
                frame_count += 1
                status = f'Captured {frame_count}/{frames}'
                cv2.putText(frame, status, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            else:
                cv2.putText(frame, 'Hands not detected', (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            cv2.imshow('Record ISL Sign', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

    if len(sequence) != frames:
        print(f'Failed to capture full sequence: only {len(sequence)} frames.')
        return None

    sequence = np.stack(sequence, axis=0)  # shape: (frames, 132)
    return sequence


def main():
    parser = argparse.ArgumentParser(
        description='Record ISL signs and save landmark sequences as .npy files.')
    parser.add_argument('--sign',   type=str, help='Sign name to record')
    parser.add_argument('--output', type=str, default=DEFAULT_OUTPUT_DIR,
                        help='Output base data directory')
    parser.add_argument('--frames', type=int, default=30,
                        help='Number of frames per sequence')
    parser.add_argument('--list',   action='store_true',
                        help='List available sign names')
    args = parser.parse_args()

    if args.list:
        for name in SIGN_NAMES:
            print(name)
        return

    if not args.sign:
        print('Please specify a sign with --sign "Sign Name" or use --list.')
        return

    sign_name = args.sign.strip()
    if sign_name not in SIGN_NAMES:
        print(f'Unknown sign: {sign_name}')
        print('Use --list to see valid signs.')
        return

    sequence = capture_sequence(sign_name, args.output, frames=args.frames)
    if sequence is None:
        print('Recording failed or aborted.')
        return

    save_path = save_sequence(sign_name, sequence, args.output)
    print(f'Saved sequence to: {save_path}  shape={sequence.shape}')
    print(f'Frame vector layout: [0:63] left shape | [63:126] right shape | '
          f'[126:129] left wrist root | [129:132] right wrist root')


if __name__ == '__main__':
    main()
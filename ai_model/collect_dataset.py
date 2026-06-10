import os
import cv2

GESTURE_LABELS = [
    'Open Palm',
    'Fist',
    'Victory',
    'Thumbs Up',
    'Thumbs Down',
    'Rock Sign',
    'Pointing',
    'Okay Sign',
]

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'dataset')

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

for label in GESTURE_LABELS:
    os.makedirs(os.path.join(OUTPUT_DIR, label), exist_ok=True)


def collect_images(label, max_images=200):
    cap = cv2.VideoCapture(0)
    saved = 0
    print(f'Collecting images for {label}. Press SPACE to capture, ESC to exit.')

    while cap.isOpened() and saved < max_images:
        success, frame = cap.read()
        if not success:
            continue
        frame = cv2.flip(frame, 1)
        cv2.putText(frame, f'Label: {label}', (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, f'Saved: {saved}/{max_images}', (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imshow('Collect Dataset', frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        if key == 32:
            filename = os.path.join(OUTPUT_DIR, label, f'{label}_{saved:03d}.png')
            roi = frame
            cv2.imwrite(filename, roi)
            saved += 1
    cap.release()
    cv2.destroyAllWindows()
    print(f'Finished collecting {saved} images for: {label}')


if __name__ == '__main__':
    print('Gesture dataset capture tool.')
    print('Available labels:')
    for idx, label in enumerate(GESTURE_LABELS, 1):
        print(f'{idx}. {label}')
    choice = input('Enter label number to collect or 0 to quit: ').strip()
    if choice.isdigit():
        idx = int(choice)
        if 1 <= idx <= len(GESTURE_LABELS):
            collect_images(GESTURE_LABELS[idx - 1])
        else:
            print('Exiting.')
    else:
        print('Invalid selection.')
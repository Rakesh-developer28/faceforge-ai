import cv2
import insightface
from insightface.app import FaceAnalysis

app = FaceAnalysis(name='buffalo_l')
app.prepare(ctx_id=-1, det_size=(1024, 1024))

swapper = insightface.model_zoo.get_model(
    r"C:\Users\Asus-2025\.insightface\models\inswapper_128.onnx"
)

# Load target
target_person = cv2.imread(r"C:\img transformer\rash.jpg")
target_faces = app.get(target_person)

if len(target_faces) == 0:
    print("No face found")
    exit()

# Best face
source_face = max(target_faces, key=lambda x: x.det_score)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    faces = app.get(frame)
    res = frame.copy()

    faces = sorted(faces, key=lambda x: x.det_score, reverse=True)

    if len(faces) > 0:
        res = swapper.get(res, faces[0], source_face, paste_back=True)
        res = cv2.GaussianBlur(res, (3,3), 0)

    cv2.imshow("Accurate AI Swap", res)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
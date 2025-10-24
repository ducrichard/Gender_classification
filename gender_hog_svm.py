import os
import cv2
import numpy as np
from tqdm import tqdm
from skimage.feature import hog
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import random


dataset_dir = "Dataset/"
image_size = (128, 128)
train_samples= 2000
test_samples = 500

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

def detect_face_and_crop(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)
    if len(faces) == 0:
        return None  
    x, y, w, h = faces[0]  
    face = gray[y:y+h, x:x+w]
    return cv2.resize(face, (128, 128))

def load_images_from_folder(folder, max_images):
    images = []
    files = os.listdir(folder)
    random.shuffle(files)  # trộn ngẫu nhiên
    for filename in tqdm(files[:max_images]):
        img_path = os.path.join(folder, filename)
        image = cv2.imread(img_path)
        if image is None:
            continue
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, image_size)

        face = detect_face_and_crop(image)
        if face is not None:
            features = hog(
                resized,
                orientations=9,
                pixels_per_cell=(8, 8),
                cells_per_block=(2, 2),
                block_norm='L2-Hys',
                transform_sqrt=True
            )
        images.append(features)
    return images

train_male_dir = os.path.join(dataset_dir, "Train/Male/")
train_female_dir = os.path.join(dataset_dir, "Train/Female/")

X_male = load_images_from_folder(train_male_dir, train_samples)
X_female = load_images_from_folder(train_female_dir, train_samples)

y_male = [0] * len(X_male)      # 0 = Male
y_female = [1] * len(X_female)  # 1 = Female

X_train = np.array(X_male + X_female)
y_train = np.array(y_male + y_female)
test_male_dir = os.path.join(dataset_dir, "Test/Male")
test_female_dir = os.path.join(dataset_dir, "Test/Female")

X_male_test = load_images_from_folder(test_male_dir, test_samples)
X_female_test = load_images_from_folder(test_female_dir, test_samples)

y_male_test = [0] * len(X_male_test)
y_female_test = [1] * len(X_female_test)

X_test = np.array(X_male_test + X_female_test)
y_test = np.array(y_male_test + y_female_test)


scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("Training SVM...")
svm = SVC(kernel='linear', C=1.0)
svm.fit(X_train, y_train)

y_pred = svm.predict(X_test)
print("\n=== Báo cáo phân loại ===")
print(classification_report(y_test, y_pred))
print("\n=== Ma trận nhầm lẫn ===")
print(confusion_matrix(y_test, y_pred))

joblib.dump((scaler, svm), "gender_hog_svm.pkl")
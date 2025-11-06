# plant_species_identification.py

import cv2
import numpy as np
import os
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from skimage.feature import local_binary_pattern
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns

# Parameters for Local Binary Pattern (LBP)
RADIUS = 3
N_POINTS = 8 * RADIUS

def extract_lbp_features(image):
    """Extract LBP features from an image."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    lbp = local_binary_pattern(gray, N_POINTS, RADIUS, method="uniform")
    (hist, _) = np.histogram(lbp.ravel(),
                             bins=np.arange(0, N_POINTS + 3),
                             range=(0, N_POINTS + 2))
    hist = hist.astype("float")
    hist /= (hist.sum() + 1e-6)  # Normalize histogram
    return hist

def load_dataset(dataset_path):
    """Load dataset and extract features and labels."""
    features = []
    labels = []
    for species in os.listdir(dataset_path):
        species_folder = os.path.join(dataset_path, species)
        if not os.path.isdir(species_folder):
            continue
        for img_name in os.listdir(species_folder):
            img_path = os.path.join(species_folder, img_name)
            image = cv2.imread(img_path)
            if image is None:
                continue
            feature = extract_lbp_features(image)
            features.append(feature)
            labels.append(species)
    return np.array(features), np.array(labels)

def main():
    dataset_path = "data/plant_leaves"  # Adjust to your folder location

    print("Loading dataset...")
    features, labels = load_dataset(dataset_path)

    print("Encoding labels...")
    le = LabelEncoder()
    labels_encoded = le.fit_transform(labels)

    print("Splitting dataset...")
    X_train, X_test, y_train, y_test = train_test_split(features, labels_encoded,
                                                        test_size=0.2, random_state=42)

    print("Training SVM classifier...")
    svm = SVC(kernel='linear', probability=True)
    svm.fit(X_train, y_train)

    print("Predicting test data...")
    y_pred = svm.predict(X_test)

    print("Classification report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    accuracy = accuracy_score(y_test, y_pred)
    print(f"Test Accuracy: {accuracy * 100:.2f}%")

    # Plot confusion matrix
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(10, 7))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=le.classes_, yticklabels=le.classes_)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.show()

if __name__ == "__main__":
    main()

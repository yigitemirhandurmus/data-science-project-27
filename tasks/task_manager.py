"""
DS-27 — Iris Classification Pipeline
Makine öğrenmesinin tam akışını uygulayacaksın: yükle → böl → ölçekle → eğit
→ değerlendir → tahmin et.

Her fonksiyonun pass kısmını doldur. Testleri çalıştır, hepsi geçene kadar
iterate et: `python watch.py` veya `pytest tests/test_question.py -v`
"""

import joblib
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


# 1. Iris veri setini yükle
def load_iris_data():
    """
    sklearn.datasets.load_iris kullanarak veri yükle.

    Returns:
        dict: {
            'X': feature matrix (numpy array, shape (150, 4)),
            'y': target vector (numpy array, shape (150,)),
            'feature_names': feature adları (list, 4 eleman),
            'target_names': sınıf adları (list — setosa, versicolor, virginica)
        }
    """
    iris = load_iris()
    return {
        'X': iris.data,
        'y': iris.target,
        'feature_names': list(iris.feature_names),
        'target_names': iris.target_names.tolist(),
    }


# 2. Veriyi train ve test olarak böl
def split_data(X, y):
    """
    train_test_split kullan:
    - test_size=0.2
    - random_state=42 (tekrarlanabilirlik)
    - stratify=y (sınıf dengesi korunsun)

    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


# 3. Feature scaling — StandardScaler ile
def scale_features(X_train, X_test):
    """
    StandardScaler kullan:
    - Train'de: fit_transform
    - Test'te: SADECE transform (fit DEĞİL — leakage'a sebep olur!)

    Returns:
        tuple: (X_train_scaled, X_test_scaled, scaler)
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler


# 4. KNN modeli eğit
def train_knn_model(X_train, y_train, k=5):
    """
    KNeighborsClassifier(n_neighbors=k) ile model oluştur ve eğit.

    Returns:
        sklearn.neighbors.KNeighborsClassifier: Eğitilmiş model
    """
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)
    return model


# 5. Modeli değerlendir
def evaluate_model(model, X_test, y_test):
    """
    accuracy_score ve confusion_matrix hesapla.

    Returns:
        dict: {
            'accuracy': float (0-1 arası),
            'confusion_matrix': numpy array (shape (3, 3))
        }
    """
    y_pred = model.predict(X_test)
    return {
        'accuracy': float(accuracy_score(y_test, y_pred)),
        'confusion_matrix': confusion_matrix(y_test, y_pred),
    }


# 6. Yeni çiçek için tür tahmini
def predict_species(model, scaler, measurements, target_names):
    """
    Yeni ölçümler için tahmin yap.

    Args:
        model: eğitilmiş model
        scaler: fit edilmiş scaler
        measurements: list, örn [5.1, 3.5, 1.4, 0.2]
        target_names: ['setosa', 'versicolor', 'virginica']

    Returns:
        str: tahmin edilen tür ismi

    İpucu: scaler.transform([measurements]) → 2D'ye çevir, ardından
           model.predict[0] → indeks → target_names[indeks]
    """
    measurements_scaled = scaler.transform([measurements])
    predicted_index = model.predict(measurements_scaled)[0]
    return str(target_names[predicted_index])


# 7. En iyi k'yı bul (test accuracy üzerinden)
def find_best_k(X_train, y_train, X_test, y_test, k_values):
    """
    Verilen k_values listesindeki her değer için modeli eğit, test
    accuracy'sini hesapla ve en iyisini bul.

    Args:
        k_values: list of int, örn [1, 3, 5, 7, 10]

    Returns:
        dict: {
            'best_k': int (en iyi k),
            'best_accuracy': float (en iyi accuracy),
            'all_scores': {k: accuracy, ...} dict
        }
    """
    all_scores = {}
    for k in k_values:
        model = train_knn_model(X_train, y_train, k=k)
        eval_result = evaluate_model(model, X_test, y_test)
        all_scores[k] = eval_result['accuracy']

    best_k = max(all_scores, key=all_scores.get)
    return {
        'best_k': int(best_k),
        'best_accuracy': float(all_scores[best_k]),
        'all_scores': all_scores,
    }


# 8. Modeli ve scaler'ı kaydet (pickle ile)
def save_model(model, scaler, path='model.pkl'):
    """
    Model ve scaler'ı tek bir dictionary olarak joblib ile kaydet.
    Yapı: {'model': model, 'scaler': scaler}

    Returns:
        str: kaydedilen dosya yolu
    """
    artifact = {'model': model, 'scaler': scaler}
    joblib.dump(artifact, path)
    return str(path)


# 9. Kayıtlı modeli yükle
def load_model(path='model.pkl'):
    """
    joblib.load ile dosyayı yükle.

    Returns:
        dict: {'model': ..., 'scaler': ...}
    """
    return joblib.load(path)


# 10. Tüm pipeline'ı uçtan uca çalıştır
def run_pipeline():
    """
    Yukarıdaki fonksiyonları kullanarak tam akışı yap:
    1. load_iris_data
    2. split_data
    3. scale_features
    4. train_knn_model (k=5)
    5. evaluate_model
    6. find_best_k (k_values=[1, 3, 5, 7, 10])
    7. predict_species ([5.1, 3.5, 1.4, 0.2] ölçümleri için)

    Returns:
        dict: {
            'test_accuracy': float (k=5 modelin test accuracy'si),
            'confusion_matrix': numpy array,
            'feature_names': list,
            'target_names': list,
            'best_k': int (find_best_k'nın bulduğu k),
            'best_k_accuracy': float (o k'nın accuracy'si),
            'sample_prediction': str (örnek ölçümün tahmin edilen türü)
        }
    """
    data = load_iris_data()
    X_train, X_test, y_train, y_test = split_data(data['X'], data['y'])
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
    model = train_knn_model(X_train_scaled, y_train, k=5)
    eval_result = evaluate_model(model, X_test_scaled, y_test)
    best_k_result = find_best_k(
        X_train_scaled,
        y_train,
        X_test_scaled,
        y_test,
        k_values=[1, 3, 5, 7, 10],
    )
    sample_prediction = predict_species(
        model,
        scaler,
        [5.1, 3.5, 1.4, 0.2],
        data['target_names'],
    )

    return {
        'test_accuracy': eval_result['accuracy'],
        'confusion_matrix': eval_result['confusion_matrix'],
        'feature_names': data['feature_names'],
        'target_names': data['target_names'],
        'best_k': best_k_result['best_k'],
        'best_k_accuracy': best_k_result['best_accuracy'],
        'sample_prediction': sample_prediction,
    }


if __name__ == "__main__":
    result = run_pipeline()
    print("📊 Pipeline Sonuçları:")
    print(f"  Test Accuracy: {result['test_accuracy']:.2%}")
    print(f"  Confusion Matrix:\n{result['confusion_matrix']}")
    
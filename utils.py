import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

def bersihkan_data(df, data_latih=True, nilai_umur=None, nilai_tiket=None):
    """
    Fungsi ini digunakan untuk membersihkan data mentah 
    """
    fitur = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare']
    df_bersih = df[fitur].copy()
    
    # Ubah teks jenis kelamin jadi angka
    df_bersih['Sex'] = df_bersih['Sex'].map({'female': 0, 'male': 1})
    
    # Mencari rata-rata jika ini adalah data latih
    if data_latih:
        nilai_umur = df_bersih['Age'].mean()
        nilai_tiket = df_bersih['Fare'].mean()
        
    # Tambal data yang kosong
    df_bersih['Age'] = df_bersih['Age'].fillna(nilai_umur)
    df_bersih['Fare'] = df_bersih['Fare'].fillna(nilai_tiket)
    
    # Mengembalikan data bersih dan nilai rata-rata (untuk menambal data ujian nanti)
    return df_bersih, nilai_umur, nilai_tiket


def latih_model(X, y):
    """
    Fungsi ini digunakan untuk melatih model Logistic Regression
    """
    # Membagi data jadi data train (80%) dan data test (20%)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Membuat model
    model = LogisticRegression(solver='lbfgs', random_state=42, max_iter=1000)
    model.fit(X_train, y_train)
    
    # Mengukur seberapa pintar model ini (try-out)
    tebakan = model.predict(X_test)
    akurasi = accuracy_score(y_test, tebakan)
    print(f"Akurasi: {akurasi * 100:.2f}%")
    
    # Mengajari model dengan SEMUA data (100%) agar siap menebak data Kaggle
    model.fit(X, y)
    
    return model

import multiprocessing
import numpy as np
import time

# Fungsi yang akan dijalankan oleh setiap proses secara paralel
def hitung_baris(args):
    idx_baris, matriks_A, matriks_B = args
    # Mengalikan satu baris matriks A dengan seluruh kolom matriks B
    hasil_baris = np.dot(matriks_A[idx_baris], matriks_B)
    return idx_baris, hasil_baris

def perkalian_matriks_paralel(A, B):
    jumlah_baris = A.shape[0]
    
    # Menyiapkan argumen data untuk dikirim ke setiap core CPU
    tugas = [(i, A, B) for i in range(jumlah_baris)]
    
    # Menggunakan Pool untuk membagi tugas secara otomatis ke semua core CPU yang tersedia
    jumlah_cpu = multiprocessing.cpu_count()
    print(list(f"Menggunakan {jumlah_cpu} core CPU secara paralel..."))
    
    with multiprocessing.Pool(processes=jumlah_cpu) as pool:
        hasil = pool.map(hitung_baris, tugas)
    
    # Menyusun kembali hasil baris-baris menjadi satu matriks utuh
    C = np.zeros((A.shape[0], B.shape[1]))
    for idx_baris, hasil_baris in hasil:
        C[idx_baris] = hasil_baris
        
    return C

if __name__ == "__main__":
    # Menentukan ukuran matriks (misal 800x800 agar terasa beban komputasinya)
    UKURAN = 800
    A = np.random.rand(UKURAN, UKURAN)
    B = np.random.rand(UKURAN, UKURAN)
    
    print("Memulai komputasi paralel...")
    waktu_mulai = time.time()
    
    matriks_hasil = perkalian_matriks_paralel(A, B)
    
    waktu_selesai = time.time()
    print(f"Selesai! Waktu eksekusi: {waktu_selesai - waktu_mulai:.4f} detik")
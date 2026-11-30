# Parallel News Processing

**Analisis dan Perbandingan Kinerja SISD dan MIMD pada Pemrosesan Sentimen Berita Menggunakan BERT**

## 1. Deskripsi Proyek

Parallel News Processing merupakan proyek yang mengimplementasikan dan membandingkan dua pendekatan pemrosesan komputasi, yaitu **SISD (Single Instruction, Single Data)** dan **MIMD (Multiple Instruction, Multiple Data)** dalam proses analisis sentimen berita.

Proyek ini menggunakan model *Bidirectional Encoder Representations from Transformers* (BERT) untuk melakukan klasifikasi sentimen terhadap teks berita ke dalam tiga kategori, yaitu positif, netral, dan negatif.

Fokus utama proyek bukan membandingkan akurasi beberapa algoritma klasifikasi, melainkan mengevaluasi pengaruh pendekatan pemrosesan sekuensial dan paralel terhadap waktu eksekusi, throughput, speedup, dan efisiensi pemrosesan.

## 2. Tujuan Proyek

Tujuan pengembangan proyek ini adalah:

- Mengimplementasikan pemrosesan sentimen berita menggunakan model BERT.
- Menerapkan pendekatan SISD sebagai pemrosesan sekuensial.
- Menerapkan pendekatan MIMD menggunakan multiprocessing dengan dua worker.
- Membandingkan waktu eksekusi kedua pendekatan pada ukuran data yang berbeda.
- Mengukur speedup dan efisiensi dari pemrosesan paralel.
- Memastikan hasil prediksi SISD dan MIMD tetap konsisten.

## 3. Teknologi yang Digunakan

| Teknologi | Kegunaan |
|---|---|
| Python | Bahasa pemrograman utama |
| PyTorch | Framework komputasi model |
| Hugging Face Transformers | Memuat dan menjalankan model BERT |
| Pandas | Pengolahan dataset |
| Multiprocessing | Menjalankan beberapa proses secara paralel |
| Feedparser | Mengambil berita melalui RSS |
| BeautifulSoup | Membersihkan konten HTML |

Model yang digunakan: `dwili/bert-bahasa-sentimen-berita`.

## 4. Alur Kerja Sistem

Secara umum, sistem memiliki tahapan sebagai berikut:

1. **Pengumpulan berita**

   Berita dikumpulkan melalui RSS ANTARA. Informasi yang diperoleh mencakup judul, ringkasan, tanggal publikasi, tautan, sumber, dan teks berita.

2. **Preprocessing**

   Teks berita dibersihkan melalui normalisasi Unicode, perubahan huruf menjadi lowercase, penghapusan URL, dan normalisasi whitespace.

3. **Analisis sentimen**

   Teks berita diproses menggunakan model BERT untuk menghasilkan label sentimen dan confidence score.

4. **Pemrosesan SISD**

   Data diproses secara berurutan menggunakan satu alur eksekusi. Setiap berita dianalisis sebelum sistem melanjutkan ke berita berikutnya.

5. **Pemrosesan MIMD**

   Data dibagi ke beberapa worker menggunakan multiprocessing. Setiap worker menjalankan proses inferensi secara independen.

6. **Benchmark dan validasi**

   Waktu eksekusi, throughput, speedup, dan efisiensi dihitung. Hasil prediksi SISD dan MIMD juga dibandingkan untuk memeriksa konsistensinya.

## 5. Perbandingan SISD dan MIMD

### SISD (Single Instruction, Single Data)

SISD merupakan pendekatan pemrosesan sekuensial. Dalam implementasi proyek ini, berita diproses satu per satu menggunakan satu proses eksekusi.

### MIMD (Multiple Instruction, Multiple Data)

MIMD diterapkan menggunakan multiprocessing dengan dua worker. Setiap worker memproses bagian data secara independen sehingga beberapa bagian pekerjaan dapat berjalan secara bersamaan.

Perbandingan dilakukan menggunakan model, dataset, dan konfigurasi inferensi yang sama agar hasil pengujian lebih adil.

## 6. Pengujian dan Dataset

Pengujian dilakukan pada tiga ukuran workload:

- 100 data
- 250 data
- 500 data

Dataset benchmark dibentuk dari 50 berita awal dengan pengulangan baris untuk menghasilkan ukuran workload yang lebih besar.

**Catatan:** Dataset 100, 250, dan 500 merupakan workload hasil pengulangan data, bukan 100, 250, dan 500 berita unik.

Pengujian dilakukan pada pendekatan SISD dan MIMD dengan dua worker. Konfigurasi thread PyTorch diatur menjadi satu intra-op thread dan satu inter-op thread pada masing-masing proses.

## 7. Hasil Benchmark

Berikut hasil pengujian yang diperoleh:

| Jumlah Data | SISD (detik) | MIMD (detik) | Speedup |
|---:|---:|---:|---:|
| 100 | 9.746 | 4.960 | 1.96x |
| 250 | 24.312 | 12.354 | 1.97x |
| 500 | 48.590 | 24.844 | 1.96x |

### Interpretasi Hasil

Berdasarkan hasil pengujian, pendekatan MIMD menghasilkan waktu eksekusi yang lebih rendah dibandingkan SISD pada seluruh ukuran workload yang diuji.

Speedup berada pada kisaran 1.96x. Dengan dua worker, efisiensi paralelisme berada pada kisaran 97.79% hingga 98.40%.

Hasil tersebut menunjukkan bahwa penerapan multiprocessing memberikan peningkatan kinerja pada konfigurasi eksperimen ini.

## 8. Validasi Konsistensi

Selain membandingkan waktu eksekusi, dilakukan validasi untuk memastikan bahwa pemrosesan paralel tidak mengubah hasil inferensi.

Validasi mencakup:

- Jumlah baris hasil pemrosesan.
- Urutan teks berita.
- Label sentimen.
- Confidence score.
- Kesesuaian hasil antara SISD dan MIMD.

Pada pengujian 100, 250, dan 500 data, hasil prediksi SISD dan MIMD menunjukkan konsistensi dengan perbedaan maksimum confidence score sebesar 0.0.

Validasi ini menunjukkan konsistensi hasil komputasi, bukan pengukuran akurasi model terhadap label ground truth.



Keterangan:

- `data/raw/`: Dataset berita hasil pengumpulan.
- `data/processed/`: Dataset hasil preprocessing dan analisis sentimen.
- `data/benchmark/`: Dataset untuk pengujian performa.
- `src/collectors/`: Modul pengumpulan berita.
- `src/preprocessing/`: Modul preprocessing teks.
- `src/sentiment/`: Modul analisis sentimen.
- `benchmarks/`: Script pengujian SISD, MIMD, dan validasi.
- `outputs/`: Hasil pengukuran performa.
- `reports/`: Dokumentasi dan laporan proyek.

## 9. Keterbatasan Eksperimen

Beberapa batasan yang perlu diperhatikan:

- Dataset benchmark berukuran 100, 250, dan 500 dibentuk melalui pengulangan 50 berita awal.
- Model sentimen menggunakan label yang belum divalidasi melalui evaluasi ground truth independen.
- Pengujian dilakukan menggunakan konfigurasi dua worker pada lingkungan perangkat keras yang digunakan.
- Hasil benchmark menggambarkan kinerja pada konfigurasi eksperimen ini dan tidak otomatis berlaku untuk semua perangkat keras atau dataset.

## 11. Kesimpulan

Proyek ini menunjukkan bahwa pendekatan MIMD menggunakan multiprocessing dapat mempercepat proses analisis sentimen berita dibandingkan pendekatan SISD pada workload yang diuji.

Dengan speedup sekitar 1.96x, pendekatan paralel memberikan peningkatan performa yang konsisten pada ukuran workload 100, 250, dan 500 data. Selain itu, validasi menunjukkan bahwa hasil prediksi SISD dan MIMD tetap konsisten.

Dengan demikian, proyek ini memperlihatkan penerapan konsep arsitektur Flynn, khususnya SISD dan MIMD, dalam pemrosesan teks menggunakan model machine learning berbasis BERT.
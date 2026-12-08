# Construction Site PPE and Missing Gear Detection

Latih detektor objek untuk menandai alat pelindung diri (APD) dan bagian tubuh yang terlihat tanpa APD pada foto konstruksi. Hasil inferensi berupa kotak, kategori, dan confidence untuk membantu peninjauan gambar. Gunakan `Person` dan `forklift` sebagai kelas konteks. Interpretasikan `no_*` sebagai lokasi bagian tubuh yang terlihat sesuai anotasi.

## 1. Persiapan dan keluaran

Jadikan folder tempat `TASK.md` berada sebagai root proyek. Kerjakan tahap 1–10 dan jalankan pipeline pada dataset lokal. Simpan `dataset/raw/` dan `dataset/manifests/` sebagai sumber baca-saja. Tulis data turunan, prediksi, dan catatan eksekusi pada jalur keluaran di bawah. Pakai path relatif, termasuk pada perintah, konfigurasi, dan laporan.

1. Inventarisasi versi Python, perangkat CPU/GPU, RAM/VRAM, dan ruang kosong. Gunakan **Ultralytics YOLO** (`ultralytics`) sebagai tech stack utama proyek ini, pilih lingkungan Python yang kompatibel dengan paket CPU/GPU yang dipakai, dan buat virtual environment. Simpan versi dependensi yang benar-benar dipakai di `requirements.txt`. Catat perangkat, versi framework, sumber bobot awal, dan seed. Gunakan seed 42 sebagai titik awal yang dapat diganti lewat konfigurasi.
2. Catat lisensi atau ketentuan sumber yang tersedia dan asal bobot pretrained di laporan. Kerjakan eksperimen lokal dan gunakan gambar lokal untuk uji serta visualisasi.

### Urutan eksekusi

Dari root proyek, pilih interpreter Python yang kompatibel dengan paket CPU atau GPU yang dipakai. Buat lingkungan virtual, pasang dependensi, lalu jalankan perintah berikut satu per satu. Lanjutkan setelah artefak tahap sebelumnya memenuhi pemeriksaan pada bagian terkait. Jadikan `run.py` dan `configs/project.yaml` jalur standar. Simpan path input, seed, parameter eksperimen, dan aturan evaluasi di konfigurasi agar dapat diperiksa ulang.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py audit --config configs/project.yaml
.\.venv\Scripts\python.exe run.py prepare --config configs/project.yaml
.\.venv\Scripts\python.exe run.py train --config configs/project.yaml --experiment baseline --run-id smoke-01 --smoke-test
.\.venv\Scripts\python.exe run.py train --config configs/project.yaml --experiment baseline --run-id baseline-01
.\.venv\Scripts\python.exe run.py train --config configs/project.yaml --experiment variant --run-id variant-01
.\.venv\Scripts\python.exe run.py evaluate --config configs/project.yaml --phase validation --runs baseline-01 variant-01
.\.venv\Scripts\python.exe run.py evaluate --config configs/project.yaml --phase holdout --protocol artifacts/evaluation/protocol.json
$gambarUji = 'dataset/raw/construction-ppe/construction-ppe/images/train/source-012007571544d108ad62099e53b8a827.jpg'
.\.venv\Scripts\python.exe run.py predict --protocol artifacts/evaluation/protocol.json --input $gambarUji --output artifacts/predictions/sample
.\.venv\Scripts\python.exe run.py visualize --protocol artifacts/evaluation/protocol.json
```

Perintah `evaluate --phase validation` menjalankan pembandingan di validation dan menghasilkan artefak pemilihan. Periksa hasilnya dan bekukan `protocol.json` sebelum menjalankan tahap holdout. Perintah holdout menggunakan checkpoint dan konfigurasi evaluasi dari protokol tersebut. Simpan perintah yang benar-benar dijalankan, termasuk versi interpreter dan perubahan perangkat atau parameter dari contoh di atas.

### Artefak per tahap

| Tahap | Artefak minimum dan isi |
| --- | --- |
| Persiapan | `run.py`, `configs/project.yaml`, dan `requirements.txt`. Konfigurasi mencakup path relatif, seed, split, preprocessing, eksperimen, evaluator, dan kriteria pemilihan. |
| Audit | `artifacts/data/audit.json` berisi jumlah sumber dan hasil validasi. `artifacts/data/issues.csv` memuat ID sampel, sumber, jenis masalah, keputusan, dan alasan. Simpan juga kasus yang diperbaiki dan kandidat duplikat yang ditinjau. |
| Persiapan data | `artifacts/data/splits.csv` berisi ID unik, path gambar dan anotasi, split, ID kelompok, metadata proyek yang tersedia, dan jumlah unit label valid. Simpan indeks atau anotasi hasil konversi di `artifacts/data/prepared/`. |
| Pelatihan | Dalam `artifacts/runs/<run_id>/`, simpan konfigurasi efektif, log, tabel metrik per epoch, checkpoint terbaik, dan checkpoint terakhir yang dapat dipakai untuk melanjutkan training. Simpan bukti smoke test pada run tersendiri. |
| Evaluasi | Simpan `artifacts/evaluation/protocol.json` dan keluaran di `artifacts/evaluation/<phase>/<split>/<experiment>/`. Setiap hasil mencantumkan ID run, identitas checkpoint, metrik ringkas pada `metrics.json`, tabel metrik per kelas atau irisan, dan prediksi yang bisa dirujuk melalui ID gambar. |
| Inferensi dan visualisasi | Simpan keluaran inferensi dan catatan pengujiannya di `artifacts/predictions/`. Simpan semua PNG yang disebut di bagian 8 di `visualizations/`. |
| Penyerahan | Simpan laporan hasil aktual di `final_report.md`. Sertakan kode sumber aplikasi Streamlit di `app/` dan satu PNG full-page untuk setiap halaman di `screenshots/`. |

## 2. Sumber data dan audit anotasi

- Baca `dataset/raw/construction-ppe/construction-ppe/`. Pasangkan file di `images/{train,val}/` dan `labels/{train,val}/` lewat stem dan nama split. Jumlah awal adalah 800 gambar train, 200 gambar val, dan 14.863 box. Cocokkan jumlah per gambar dan split dengan `manifest.jsonl`. Gunakan hash pada manifest untuk memeriksa duplikat identik.
- Gunakan urutan kelas di [data.yaml](dataset/raw/construction-ppe/construction-ppe/data.yaml). ID 0–11 masing-masing adalah `helmet`, `gloves`, `vest`, `boots`, `goggles`, `Person`, `no_helmet`, `no_goggle`, `no_gloves`, `no_boots`, `forklift`, dan `no_vest`.
- Parse tiap baris sebagai ID kelas dan empat angka YOLO ter-normalisasi, yaitu pusat x, pusat y, lebar, dan tinggi. Cek tiap pasangan gambar-label, ID, angka finite, luas positif, dan batas box setelah konversi ke piksel. Catat file kosong dan baris ambigu. Jika koreksi koordinat tepi diperlukan, simpan versi koreksi terpisah serta hitung box terdampak.
- Hitung distribusi gambar, box, kelas, dan luas box relatif terhadap luas gambar. Periksa contoh APD kecil, beberapa pekerja, kelas `no_*`, dan oklusi dengan overlay. Catat campuran gambar hasil pengumpulan dan generasi serta tingkat detail metadata lokal yang tersedia. [README dataset](dataset/raw/construction-ppe/construction-ppe/README.md)

## 3. Pembagian data

1. Kunci 200 gambar dari `val` bawaan sebagai holdout lokal. Buat validation internal sekitar 20% dari 800 gambar `train` setelah audit. Gunakan kelompok duplikat atau variasi gambar dan sebaran multilabel agar kelas langka terwakili sejauh memungkinkan.
2. Simpan split final dan jumlah gambar serta box per kelas. Bila kelompok menyentuh holdout, keluarkan salinan kelompok itu dari train dan validation internal. Catat setiap keputusan.
3. Gunakan validation internal untuk memilih backbone, resolusi, checkpoint, NMS, dan confidence. Laporkan holdout sebagai pengukuran dalam distribusi lokal. Bukti penerapan di lokasi konstruksi lain memerlukan citra independen.

## 4. Pemeriksaan pipeline sebelum pelatihan

1. Gunakan aturan validasi yang sama untuk audit dan konversi. Pertahankan ID gambar yang stabil dan tautkan setiap koreksi atau eksklusi ke sumbernya. Periksa hash file lintas split dan nilai kemiripan kandidat dari metadata, urutan pengambilan, atau gambar. Masukkan gambar berkaitan ke kelompok yang sama saat membuat split internal. Jika kelompok menyentuh holdout yang keanggotaannya dikunci, pertahankan keanggotaan holdout dan keluarkan anggota terkait dari train dan validation.
2. Terapkan augmentasi hanya pada train. Gunakan transformasi deterministik pada validation dan holdout. Gunakan kembali preprocessing model pada CLI inferensi dan dokumentasikan resize, padding, normalisasi, dan pemetaan balik ke dimensi asli.

### Syarat sebelum pelatihan utama

1. Cocokkan ID pada indeks, label hasil konversi, dan `splits.csv`. Setiap gambar valid yang digunakan mempunyai satu ID dan satu split. Hitung ulang jumlah gambar, anotasi valid, negatif valid, dan sampel yang dikeluarkan. Jelaskan selisih terhadap inventaris awal dari daftar masalah.
2. Simpan kriteria pengelompokan, seed, dan hasil pemeriksaan duplikat lintas split. Ulangi `prepare` dengan konfigurasi yang sama dan periksa bahwa keanggotaan serta ID kelompok identik. Simpan SHA-256 `splits.csv` bersama konfigurasi run.
3. Jalankan smoke test pada sampel dari train dan validation. Lakukan minimal satu update optimizer, satu forward validation, pemuatan checkpoint dari proses baru, serta pembuatan satu keluaran inferensi. Periksa nilai loss, ID label, bentuk tensor, dan overlay pada ukuran asli. Lanjutkan pelatihan utama setelah pengecekan lulus.

### Uji khusus proyek

- Uji konversi baris YOLO pada box di tengah dan box yang menyentuh tepi. Bandingkan koordinat hasil konversi dengan overlay sebelum dan setelah letterbox. Validasi ID kelas dan jumlah box untuk masing-masing gambar, termasuk contoh dengan APD, label `no_*`, dan kelas konteks.

## 5. Training dan perbandingan model

1. Fine-tune detektor ringan **Ultralytics YOLO** (misalnya varian `n`/`s` dari bobot pretrained resmi Ultralytics). Gunakan input 640 piksel sebagai titik awal. Periksa resolusi aktual, dukungan objek kecil, dan jumlah box per gambar sebelum menetapkan batch size dan batas deteksi.
2. Latih varian dengan input lebih tinggi, misalnya 960 piksel, untuk menguji apakah detail APD kecil memberi manfaat. Pertahankan backbone, bobot awal, split, dan jadwal training sebanding. Jika batch size perlu diperkecil, catat batch efektif serta perubahan yang diperlukan.
3. Pilih checkpoint berdasarkan mAP50–95 validation internal. Tetapkan satu operating point untuk metrik berbasis confidence dari validation dengan memeriksa precision dan recall lima kelas `no_*`. Catat nilai threshold, dasar pemilihan, dan latensi inferensi pada perangkat yang dipakai.

### Pelaksanaan dan pencatatan

- Rekam arsitektur, bobot awal, ukuran input, optimizer, learning rate, batch size, jumlah epoch atau update, aturan penghentian, augmentasi, seed, dan cara pemilihan checkpoint. Simpan checkpoint terbaik berdasarkan validation dan checkpoint terakhir yang dapat dilanjutkan, beserta log train dan validation per epoch.
- Jika perangkat kehabisan memori atau training terputus, lanjutkan dari checkpoint yang cocok atau sesuaikan batch size dan kapasitas model. Bila subset train diperlukan, pilih subset ber-seed yang mewakili irisan utama, rekam cakupannya, lalu jalankan ulang pembanding pada subset yang sama. Catat batasan perangkat dan eksperimen yang benar-benar selesai.

### Penguncian konfigurasi evaluasi

- Simpan anggaran eksperimen dan aturan pemilihan di konfigurasi sebelum pelatihan. Bandingkan eksperimen dengan split, evaluator, dan dukungan kelas yang sama. Untuk varian yang hanya mengubah inferensi, gunakan checkpoint yang sama dengan baseline.
- Gunakan validation untuk menyimpan tabel kandidat model atau pascaproses, metrik pemilihan, aturan jika skor seri, serta konfigurasi terpilih. Isi `artifacts/evaluation/protocol.json` dengan hash split, ID run, jalur dan SHA-256 checkpoint, split evaluasi, versi atau konfigurasi evaluator, parameter preprocessing dan pascaproses, serta konfigurasi untuk setiap pembanding akhir.
- Simpan satu hasil evaluasi per kombinasi fase, split, dan eksperimen. Jalankan ulang dengan protokol yang sama untuk memverifikasi hasil jika diperlukan. Catat kegagalan dan pemulihan pada log. Saat melanjutkan training, gunakan checkpoint terakhir yang cocok dengan konfigurasi dan split. Beri ID baru pada run dengan konfigurasi berbeda dan catat hubungan antar-run.

### Pemilihan model dan pascaproses

- Bandingkan resolusi awal 640 piksel dengan 960 piksel memakai inisialisasi yang sama. Catat resolusi aktual, batch efektif, dan jumlah update optimizer. Jika 960 piksel melampaui kapasitas perangkat, pilih resolusi pembanding yang masih lebih tinggi dan catat nilai aktual. Pilih model menurut mAP50–95 validation, lalu gunakan latensi validation untuk memutuskan jika skornya seri.
- Untuk setiap resolusi, pilih satu threshold confidence menggunakan macro F1 kelas `no_*` yang memiliki ground truth pada validation. Catat tabel precision dan recall di setiap nilai yang dicoba. Pada skor seri, utamakan macro recall. Pakai konfigurasi NMS dan batas deteksi yang dipilih dari validation saat mengevaluasi kedua resolusi pada holdout.

## 6. Evaluasi holdout dan analisis kesalahan

1. Hitung mAP50–95, AP50, dan AP per kelas. Hitung precision dan recall tiap kelas `no_*` pada operating point yang sudah ditetapkan. Sebutkan ambang IoU untuk metrik pada operating point dan jumlah ground truth per kelas.
2. Periksa lima pasangan `helmet/no_helmet`, `goggles/no_goggle`, `gloves/no_gloves`, `boots/no_boots`, dan `vest/no_vest`. Tinjau box yang tumpang tindih dengan label berlawanan, label yang terlewat, duplikasi, serta latar yang salah terdeteksi. Sertakan ukuran sampel saat membandingkan APD kecil dengan APD yang lebih besar.
3. Kelompokkan temuan tertutupnya tangan, kaki, atau area kepala sebagai batas visibilitas dalam telaah kualitatif. Jelaskan konsekuensi false positive dan false negative untuk peninjauan manusia. Simpan metrik per kelas, prediksi, dan contoh gambar terkait di `artifacts/evaluation/`.

### Rincian metrik dan pemeriksaan

- Laporkan metrik untuk kedua resolusi dan tandai model pilihan berdasarkan validation. Gunakan pencocokan kelas dan IoU 0,50 untuk precision dan recall pada operating point. Hitung dukungan dan false positive/false negative untuk masing-masing kelas `no_*`. Untuk analisis konflik pasangan, tandai prediksi APD dan `no_*` yang saling bertumpang tindih, lalu konfirmasi apakah keduanya merujuk pada bagian tubuh yang sama melalui overlay.

## 7. Inferensi dan verifikasi keluaran

Jalankan CLI dari proses baru dengan protokol yang memuat checkpoint dan konfigurasi terpilih. Uji satu gambar valid, satu folder, path yang tidak ditemukan, dan file rusak atau format yang tidak didukung. Pada folder dengan campuran input valid dan rusak, simpan hasil input valid serta status per file. Jaga file sumber dan beri nama keluaran yang unik untuk input yang berpotensi memiliki nama sama.

Catat tiap pengujian di `artifacts/predictions/verification.csv` dengan perintah, status, pesan kesalahan bila ada, dan jalur keluaran. Uji prediksi kosong dengan input yang sesuai atau threshold dari salinan protokol khusus pengujian. Gunakan protokol terpilih untuk menghasilkan contoh final. Hasil yang diharapkan untuk prediksi tanpa deteksi adalah daftar box kosong dan hitungan nol bila proyek menghasilkan hitungan.

Ekspor JSON dengan nama gambar, dimensi asli, daftar box `[xmin, ymin, xmax, ymax]` dalam piksel, ID dan nama kelas, dan confidence. Buat overlay dengan legenda yang membedakan kelas APD dan `no_*`. Periksa bahwa box sesuai area tubuh pada gambar asli walaupun input model mengalami padding.

## 8. Visualisasi PNG wajib

Simpan semua file berikut di `visualizations/`.

| File PNG | Isi |
| --- | --- |
| `01_class_distribution.png` | Jumlah instance tiap kelas per split, dengan pemisahan kelas APD, `no_*`, dan kelas konteks. |
| `02_box_size_distribution.png` | Distribusi luas relatif box, termasuk perbandingan kelas APD kecil. |
| `03_training_curves.png` | Loss dan mAP validation per epoch untuk kedua resolusi. |
| `04_holdout_metrics.png` | Perbandingan AP per kelas dan precision–recall untuk kelas `no_*`. |
| `05_prediction_examples.png` | Ground truth dan prediksi untuk kasus benar, APD kecil atau terhalang, dan salah deteksi `no_*`. |

Buat ulang visualisasi lewat CLI dari metrik dan prediksi yang tersimpan. Ekspor PNG dengan judul, label sumbu, satuan, legenda, dan nama split yang jelas. Gunakan warna dan skala yang konsisten. Sertakan contoh berhasil dan gagal beserta ID gambar dan alasan pemilihannya. Buka semua PNG setelah ekspor dan cocokkan angka, dukungan sampel, dan judul panel dengan data pendukung. Catat temuan tiap PNG di `final_report.md`.

## 9. Aplikasi Streamlit wajib

Buat aplikasi Streamlit agar peninjau dapat mengunggah satu foto dan memfilter kelas atau confidence. Tampilkan overlay pada resolusi yang cukup untuk pemeriksaan. Ikuti langkah berikut.

1. Simpan sumber aplikasi di `app/`, atur dark mode pada semua halaman, dan gunakan checkpoint serta preprocessing CLI yang sudah lolos verifikasi.
2. Uji navigasi dan fitur utama dengan input valid, input tidak valid, hasil kosong, serta perubahan kontrol yang tersedia. Pastikan model dan hasil contoh dapat dimuat saat aplikasi dijalankan dari petunjuk dalam laporan.
3. Buat inventaris halaman. Buka setiap halaman secara bergantian, tampilkan data atau hasil yang representatif, lalu tunggu font, gambar, grafik, dan prediksi selesai dimuat. Ambil satu **screenshot PNG full-page untuk setiap halaman**, dari bagian paling atas sampai bagian paling bawah. Jika ada panel dengan scroll internal, perluas tampilan yang relevan supaya kontennya ikut tertangkap. Simpan dengan nama halaman yang jelas di `screenshots/`.
4. Buka setiap PNG dan cocokkan dengan inventaris halaman. Pastikan dark mode terlihat, seluruh bagian tercakup, serta teks, gambar, dan grafik utuh dan rapi. Ulangi tangkapan yang terpotong, menampilkan area kosong saat loading, atau berisi elemen tumpang tindih. Tautkan seluruh screenshot dan perintah untuk menjalankan aplikasi di laporan.

## 10. Laporan akhir dan verifikasi

Tulis `final_report.md` di folder ini dalam Bahasa Indonesia dengan H1 yang sama dengan judul proyek di atas. Susun isinya dalam urutan berikut.

1. **Ringkasan hasil.** Nyatakan tujuan, model terpilih, hasil utama pada split akhir, dan keterbatasan yang memengaruhi interpretasi.
2. **Data dan kualitas.** Jelaskan format, sumber, aturan label, unit prediksi, jumlah gambar dan anotasi per split, kebijakan eksklusi atau perbaikan, serta hasil pemeriksaan kebocoran.
3. **Metode dan eksperimen.** Jelaskan baseline, perubahan yang diuji, konfigurasi penting, kriteria pemilihan pada validation, perangkat, dan bukti eksekusi.
4. **Hasil dan analisis kesalahan.** Sajikan tabel validation dan test yang berlabel jelas, metrik per kelas atau irisan yang relevan beserta dukungannya, contoh kegagalan, dan batas generalisasi. Tandai metrik tak terdefinisi sebagai `N/A` dengan alasan.
5. **Reproduksi dan artefak.** Sertakan perintah aktual untuk instalasi, audit, persiapan data, train, evaluasi, inferensi, dan ekspor grafik. Tautkan file konfigurasi, manifest split, checkpoint, metrik, prediksi, dan PNG menggunakan jalur relatif. Sertakan petunjuk menjalankan aplikasi Streamlit dan tautan ke screenshot setiap halaman.

Sebelum menyatakan pekerjaan selesai, periksa setiap butir berikut menggunakan artefak yang disebutkan.

- [ ] Dependensi tercatat, konfigurasi dapat dibaca, dan perintah dari root proyek telah dijalankan dengan input yang didokumentasikan.
- [ ] Audit merekonsiliasi jumlah gambar dan anotasi. Manifest split dapat dibuat ulang, pemeriksaan kebocoran tercatat, dan hash split sama dengan yang dipakai run serta evaluator.
- [ ] Smoke test lulus. Baseline dan pembanding sesuai rancangan proyek telah dijalankan. Log, metrik per epoch, checkpoint terbaik, serta checkpoint terakhir tersedia untuk setiap model yang dilatih.
- [ ] Protokol berdasarkan validation tersedia. Checkpoint dan pengaturan yang tercatat dapat dimuat ulang. Semua holdout dan irisan wajib memiliki metrik, jumlah sampel, serta prediksi pada ruang koordinat asli.
- [ ] Uji CLI mencakup input tunggal, folder, kesalahan input, dan keluaran kosong yang dapat diuji. Hasil tertulis cocok dengan overlay atau mask.
- [ ] Semua PNG wajib dibuat ulang dari artefak tersimpan, telah dibuka, dan cocok dengan tabel, split, serta contoh yang dirujuk.
- [ ] Aplikasi Streamlit dapat dijalankan, dark mode berfungsi, dan setiap halaman memiliki PNG full-page yang sudah diperiksa.
- [ ] `final_report.md` melaporkan hasil aktual, batasan, log kegagalan yang berpengaruh, perintah reproduksi, dan tautan relatif yang telah diuji.

Jika suatu tahap gagal, simpan log, perbaiki penyebabnya, dan lanjutkan dari artefak terakhir yang valid. Untuk kendala yang masih menghalangi hasil wajib, tulis tahap, penyebab, upaya pemulihan, dan bukti yang sudah tersedia. Tandai butir yang terdampak sebagai belum selesai.

# Construction Site PPE and Missing Gear Detection

## 1. Ringkasan hasil

Proyek ini melatih dan mengevaluasi detektor objek berbasis **Ultralytics YOLO (`yolo11n.pt`)** untuk menandai alat pelindung diri (APD) terpasang (`helmet`, `gloves`, `vest`, `boots`, `goggles`), bagian tubuh terlihat tanpa APD (`no_helmet`, `no_goggle`, `no_gloves`, `no_boots`, `no_vest`), serta dua kelas konteks (`Person`, `forklift`) pada citra lokasi konstruksi. Output inferensi berupa kotak pembatas pada koordinat piksel asli `[xmin, ymin, xmax, ymax]`, kategori kelas, dan skor confidence untuk membantu peninjauan keselamatan kerja oleh operator manusia.

Berdasarkan evaluasi pada **validation internal** (`160` gambar, `2.365` box ground truth), model **variant (`variant-01`, `yolo11n.pt` pada resolusi input `960x960`)** terpilih mengungguli **baseline (`baseline-01`, `640x640`)** dengan `mAP50-95` sebesar **0,5340** (vs **0,4861**) dan `mAP50` sebesar **0,7617** (vs **0,6973**). Menggunakan protokol yang dibekukan pada [protocol.json](outputs/artifacts/evaluation/protocol.json) (operating point confidence `0,25` untuk `variant` dan `0,15` untuk `baseline`, NMS IoU `0,60`, `max_det=300`), evaluasi pada **holdout lokal** (`200` gambar, `2.961` box) menghasilkan:

| Eksperimen (`run_id`) | Resolusi | Conf Threshold | Val `mAP50-95` | Val `mAP50` | Val `no_*` Macro F1 | Holdout `mAP50-95` | Holdout `mAP50` | Holdout `no_*` Macro F1 | Holdout `no_*` Macro Recall | Latensi End-to-End (ms/gbr) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `baseline` (`baseline-01`) | `640x640` | `0,15` | `0,4861` | `0,6973` | `0,5563` | `0,5223` | `0,7382` | `0,6162` | `0,5544` | `26,58` (`2,1` ms forward) |
| **`variant` (`variant-01`) [TERPILIH]** | **`960x960`** | **`0,25`** | **`0,5340`** | **`0,7617`** | **`0,6254`** | **`0,5750`** | **`0,8129`** | **`0,6942`** | **`0,6360`** | **`28,83`** (`7,2` ms forward) |

**Keterbatasan utama yang memengaruhi interpretasi:**
- **Bukan bukti generalisasi lintas lokasi:** Holdout lokal berasal dari distribusi dataset yang sama (`val` bawaan) dan mengandung campuran gambar hasil pengumpulan manusia serta gambar generatif; pembuktian kinerja di proyek konstruksi nyata yang baru tetap memerlukan citra independen dari kamera lapangan target.
- **Objek sangat kecil tetap menantang:** Meskipun resolusi `960x960` menaikkan recall objek kecil (`area < 0,25%` luas gambar, `n=1.129` pada holdout) dari `47,39%` menjadi `54,21%` dan AP50 `no_goggle` dari `0,2506` menjadi `0,4915`, kelas kacamata tidak terpakai (`no_goggle`, `95,95%` box berukuran kecil) masih memiliki recall `0,4756` dan AP50-95 `0,1243`.
- **Konflik pasangan kelas berlawanan:** Karena NMS standar berjalan per kelas, pada kasus visual yang ambigu model kadang mengeluarkan prediksi APD dan `no_*` di lokasi tubuh yang sama (`31` kasus pada `variant` vs `58` pada `baseline` di holdout), sehingga tetap memerlukan peninjauan manusia atau pascaproses lintas-pasangan.

---

## 2. Data dan kualitas

### Sumber, lisensi, dan aturan pelabelan
- **Sumber dan lisensi:** Dataset lokal di `dataset/raw/construction-ppe/construction-ppe/` adalah **Ultralytics Construction-PPE** (November 2026), berlisensi **Creative Commons Attribution 4.0 International (CC BY 4.0)** sebagaimana tercantum pada [LICENSE.txt](dataset/raw/construction-ppe/construction-ppe/LICENSE.txt) dan [README.md](dataset/raw/construction-ppe/construction-ppe/README.md).
- **Komposisi dan metadata lokal:** Dataset menggabungkan citra hasil pengumpulan manusia dan citra generatif dengan anotasi ahli manusia serta auto-anotasi AI yang ditinjau/dikoreksi oleh tim Ultralytics. Metadata lokal yang tersedia pada [manifest.jsonl](dataset/raw/construction-ppe/construction-ppe/manifest.jsonl) dan [construction-ppe.json](dataset/manifests/construction-ppe.json) mencakup nama file, split sumber, SHA-256 file, jumlah anotasi per gambar, serta dimensi citra (`577` landscape, `282` portrait, `141` square); tidak tersedia metadata ID lokasi proyek, ID kamera, maupun urutan timestamp pengambilan.
- **Skema kelas dan unit prediksi:** Unit prediksi adalah kotak pembatas objek (YOLO normalized `[class_id, xc, yc, w, h]`) untuk 12 kelas sesuai [data.yaml](dataset/raw/construction-ppe/construction-ppe/data.yaml):
  - **APD (5 kelas):** `0: helmet`, `1: gloves`, `2: vest`, `3: boots`, `4: goggles`
  - **Bagian tubuh terlihat tanpa APD (5 kelas):** `6: no_helmet`, `7: no_goggle`, `8: no_gloves`, `9: no_boots`, `11: no_vest` (merepresentasikan bagian tubuh yang tampak jelas tanpa perlengkapan, bukan sekadar oklusi)
  - **Konteks (2 kelas):** `5: Person`, `10: forklift`
- **Sumber bobot pretrained awal:** `yolo11n.pt` (bobot resmi pretrained COCO dari rilis Ultralytics `v8.4.0`, diunduh ke root kerja oleh Ultralytics saat inisialisasi).

### Hasil audit dan kebijakan perbaikan/eksklusi
Audit pada [audit.json](outputs/artifacts/data/audit.json) dan [issues.csv](outputs/artifacts/data/issues.csv) memverifikasi kesesuaian penuh dengan inventaris awal:
- **Inventaris awal:** `800` gambar `train` (`11.902` box) + `200` gambar `val` (`2.961` box) = **`1.000` gambar** dan **`14.863` box** valid, `0` file tidak berpasangan, `0` gambar korup, dan `0` gambar kosong (`0` box). Seluruh SHA-256 gambar cocok 100% dengan `manifest.jsonl` dan `construction-ppe.json`.
- **Perbaikan koordinat tepi:** Ditemukan **`94` box** pada split `train` dengan `boundary_overshoot_minor` sebesar `0,000005` di luar interval `[0, 1]` akibat pembulatan 6 desimal di tepi gambar (`<= clip_tolerance 0,0001`). Sesuai kebijakan pada [configs/project.yaml](configs/project.yaml), koordinat tersebut diklem ke `[0, 1]` dan disimpan terpisah pada [repaired_boxes.json](outputs/artifacts/data/repaired_boxes.json) serta direktori baca-tulis turunan `outputs/artifacts/data/prepared/`, sementara `dataset/raw/` dipertahankan baca-saja.
- **Deteksi duplikat dan pencegahan kebocoran:** Pemeriksaan SHA-256 menghasilkan `0` duplikat biner identik. Pemeriksaan kemiripan visual berbasis perceptual `dHash` (64-bit, ambang batas pengelompokan Hamming `<= 4`, peninjauan kandidat hingga `<= 8`) meninjau `13` pasangan kandidat pada [duplicate_candidates.csv](outputs/artifacts/data/duplicate_candidates.csv) dan mengidentifikasi **`3` pasangan near-duplicate** (Hamming `1`, `3`, dan `4`) yang membentuk kelompok **`grp_0055`** antara `train/source-3978abe9cfed5d8a5faa5a98dfe4b00a`, `train/source-efc23273c04e007083114c0f217335f0`, dan `val/source-9e10b0409f922546c35b276eb5a5756e`. Karena `200` gambar `val` bawaan dikunci sebagai `holdout`, kedua gambar `train` dalam kelompok tersebut (`16` box total) **dikeluarkan (`excluded_leak`)** dari `train` dan `val` internal agar bebas kebocoran.

### Pembagian split akhir dan pemeriksaan determinisme
Menggunakan pengelompokan near-duplicate dan stratifikasi multilabel iteratif berbasis seed `42` (`val_fraction = 0,20`), komposisi split pada [splits.csv](outputs/artifacts/data/splits.csv) dan [prepare_summary.json](outputs/artifacts/data/prepare_summary.json) adalah:

| Split | Jumlah Gambar | Jumlah Box | Gambar Negatif | Kebijakan / Keterangan |
| --- | --- | --- | --- | --- |
| `train` | `638` | `9.521` | `0` | `80,0%` dari pool train bersih (`798` gambar); rata-rata `14,92` box/gbr |
| `val` | `160` | `2.365` | `0` | `20,0%` dari pool train bersih; proporsi tiap kelas `18,8%–20,5%` |
| `holdout` | `200` | `2.961` | `0` | Dikunci dari `val` bawaan; rata-rata `14,81` box/gbr |
| `excluded_leak` | `2` | `16` (dikeluarkan) | `0` | Anggota `grp_0055` yang tumpang tindih dengan `holdout` |
| **Total** | **`1.000`** | **`14.863`** | **`0`** | `cross_split_group_leaks = 0`, `cross_split_sha256_leaks = 0` |

Eksekusi `run.py prepare` sebanyak dua kali berturut-turut menghasilkan SHA-256 `splits.csv` yang identik byte-per-byte: `d3b8f356a367f947a968a16c4760e9faf1b69116a726ce05b68f7e66aa52b314`. Uji konversi baris YOLO dan pemetaan balik letterbox pada [conversion_checks.json](outputs/artifacts/data/prepared/conversion_checks.json) memverifikasi kesalahan round-trip `< 1.2e-13` piksel pada gambar nyata (`train__source-52fd8c6b...`, `train__source-544a422e...`, `train__source-54d74f89...`) serta box tepi sintetis.

---

## 3. Metode dan eksperimen

### Lingkungan, perangkat keras, dan dependensi
- **Python & Virtual Environment:** Python `3.15.1` (`C:\Python315\python.exe`) dengan `.venv` proyek; paket dibekukan di [requirements.txt](requirements.txt).
- **Framework:** `torch 2.14.1+cu130`, `torchvision 0.29.1+cu130`, `ultralytics 8.4.226`, `streamlit 1.68.0`.
- **Perangkat:** CPU Intel Core i9-9900K (8 core / 16 logical), RAM `15,93 GiB` (`17.107.718.144` byte), GPU **NVIDIA GeForce RTX 2070 SUPER (`8.192 MiB` VRAM, ~`6,8–7,1 GiB` bebas saat pelatihan)**, ruang disk kosong `575,76 GB`.

### Rancangan baseline, varian, dan preprocessing
1. **Smoke test (`smoke-01`):** Dijalankan sebelum pelatihan utama (`2` epoch, `16` gambar train, `8` gambar val, `imgsz=640`, `batch=4`). Hasil pada [smoke_verification.json](outputs/artifacts/runs/smoke-01/smoke_verification.json) dan [smoke_overlay.jpg](outputs/artifacts/runs/smoke-01/smoke_overlay.jpg) mengonfirmasi loss finite pada seluruh epoch, pemuatan ulang checkpoint dari proses Python baru, bentuk tensor input `(1, 3, 640, 640)` dan output `(1, 16, 8400)`, rentang ID kelas valid `[0, 11]`, serta rendering overlay tepat pada ukuran gambar asli (`1536x1024`).
2. **Baseline (`baseline-01`) vs Variant (`variant-01`):** Keduanya menggunakan inisialisasi bobot sama (`yolo11n.pt`, `181` layer, `2.592.180` parameter, `6,5` GFLOPs), seed `42` (`deterministic=True`), `35` epoch, optimizer `AdamW`, `lr0=0,001`, `lrf=0,01`, `weight_decay=0,0005`, `warmup_epochs=3,0`, `patience=15`, `nbs=64`, AMP aktif, dan augmentasi khusus `train` (`mosaic=1,0`, `close_mosaic=10`, `hsv_h=0,015`, `hsv_s=0,7`, `hsv_v=0,4`, `fliplr=0,5`, `scale=0,5`, `translate=0,1`).
   - `baseline-01`: `imgsz=640`, `batch=8` (~`2.800` update gradient dengan akumulasi `nbs=64` atau `80` iterasi/epoch x `35` = `2.800` step batch).
   - `variant-01`: `imgsz=960`, `batch=4` (`160` iterasi/epoch x `35` = `5.600` step batch dengan `nbs=64` mempertahankan ukuran batch nominal yang setara; tidak terjadi OOM).
3. **Preprocessing deterministik evaluasi & inferensi:** Resize proporsional dengan padding letterbox abu-abu `(114, 114, 114)` ke dimensi target (`640x640` atau `960x960`), normalisasi piksel `[0, 1]`, lalu pemetaan balik koordinat deteksi dari ruang letterbox ke koordinat piksel gambar asli menggunakan invers rasio dan offset padding (`boxes_letterbox_to_orig`).
4. **Kriteria pemilihan & penentuan operating point:** Model dipilih berdasarkan `mAP50-95` pada validation internal (tie-breaker: latensi inferensi lebih rendah). Untuk setiap resolusi, dilakukan sweep threshold confidence `[0,10 .. 0,70]` (langkah `0,05`) pada validation dengan pencocokan kelas 1-to-1 `IoU >= 0,50` dan memilih threshold dengan **macro F1 tertinggi pada 5 kelas `no_*`** (tie-breaker: macro recall).

### Catatan kendala eksekusi & pemulihan
- Pada eksekusi awal `smoke-01`, fitur `plots=True` memicu *Windows access violation* di thread latar Ultralytics `plot_images` pada Python 3.15; parameter diubah menjadi `plots=False` di [src/train.py](src/train.py) sementara seluruh metrik per epoch tetap terekam di `results.csv` dan seluruh visualisasi dibuat terpisah melalui `run.py visualize`.
- Pada eksekusi awal `evaluate --phase validation`, `model.val()` default `workers=8` memicu error multiprocessing DataLoader Windows; diperbaiki dengan menetapkan `workers=0` secara eksplisit di [src/evaluate.py](src/evaluate.py).
- Selain itu, pada Python 3.15 + `torch 2.14.1+cu130`, proses `run.py train` mengembalikan exit code `1` setelah selesai mencetak ringkasan akhir dan menulis seluruh artefak (`best.pt`, `last.pt`, `results.csv`, `run_metadata.json`); seluruh checkpoint diverifikasi utuh melalui SHA-256 dan pemuatan ulang di proses baru pada `evaluate` dan `predict`.

---

## 4. Hasil dan analisis kesalahan

### Perbandingan Validation Internal dan Holdout Lokal
Metrik ringkas seluruh eksperimen pada `validation` (`N=160`, `2.365` box) dan `holdout` (`N=200`, `2.961` box) dari [protocol.json](outputs/artifacts/evaluation/protocol.json) dan [holdout_comparison.json](outputs/artifacts/evaluation/holdout_comparison.json):

- **`baseline` (`baseline-01`, `640x640`, `conf=0,15`):**
  - Validation: `mAP50-95 = 0,4861`, `mAP50 = 0,6973`, `no_*` Macro F1 = `0,5563`, `no_*` Macro Recall = `0,4692`, `no_*` Macro Precision = `0,6891`
  - Holdout: `mAP50-95 = 0,5223`, `mAP50 = 0,7382`, `no_*` Macro F1 = `0,6162`, `no_*` Macro Recall = `0,5544`, `no_*` Macro Precision = `0,6984`
- **`variant` (`variant-01`, `960x960`, `conf=0,25`) [TERPILIH]:**
  - Validation: `mAP50-95 = 0,5340`, `mAP50 = 0,7617`, `no_*` Macro F1 = `0,6254`, `no_*` Macro Recall = `0,5318`, `no_*` Macro Precision = `0,7754`
  - Holdout: `mAP50-95 = 0,5750`, `mAP50 = 0,8129`, `no_*` Macro F1 = `0,6942`, `no_*` Macro Recall = `0,6360`, `no_*` Macro Precision = `0,7656`

### Metrik per kelas pada Holdout (IoU pencocokan = `0,50` pada operating point)
Data berasal dari [variant/per_class_metrics.csv](outputs/artifacts/evaluation/holdout/holdout/variant/per_class_metrics.csv) dan [baseline/per_class_metrics.csv](outputs/artifacts/evaluation/holdout/holdout/baseline/per_class_metrics.csv):

| Kelas | Kelompok | GT Holdout | `variant` AP50 | `variant` AP50-95 | `variant` Prec (`0,25`) | `variant` Rec (`0,25`) | `variant` F1 | `baseline` AP50 | `baseline` AP50-95 | `baseline` Prec (`0,15`) | `baseline` Rec (`0,15`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `helmet` | APD | `294` | `0,8870` | `0,7091` | `0,9015` | `0,8401` | `0,8697` | `0,8289` | `0,6256` | `0,8197` | `0,8197` |
| `gloves` | APD | `381` | `0,8498` | `0,6756` | `0,8798` | `0,7874` | `0,8310` | `0,7943` | `0,5995` | `0,7731` | `0,7690` |
| `vest` | APD | `340` | `0,9468` | `0,7536` | `0,9057` | `0,9324` | `0,9188` | `0,9128` | `0,7080` | `0,8500` | `0,9000` |
| `boots` | APD | `481` | `0,8363` | `0,6355` | `0,8369` | `0,7360` | `0,7832` | `0,7420` | `0,5609` | `0,6521` | `0,7443` |
| `goggles` | APD | `139` | `0,9705` | `0,6645` | `0,9371` | `0,9640` | `0,9504` | `0,9452` | `0,6115` | `0,8199` | `0,9496` |
| `Person` | Konteks | `481` | `0,9500` | `0,7825` | `0,9042` | `0,9418` | `0,9226` | `0,9252` | `0,7570` | `0,7804` | `0,9085` |
| `forklift` | Konteks | `73` | `0,8313` | `0,5621` | `0,7531` | `0,8356` | `0,7922` | `0,7824` | `0,5456` | `0,7024` | `0,8082` |
| `no_helmet` | `no_*` | `179` | `0,7237` | `0,4427` | `0,7419` | `0,6425` | `0,6886` | `0,6355` | `0,3928` | `0,6842` | `0,5810` |
| `no_goggle` | `no_*` | `82` | `0,4915` | `0,1243` | `0,6190` | `0,4756` | `0,5379` | `0,2506` | `0,0705` | `0,3580` | `0,3537` |
| `no_gloves` | `no_*` | `203` | `0,7272` | `0,4271` | `0,8081` | `0,6847` | `0,7413` | `0,6182` | `0,3843` | `0,7278` | `0,6059` |
| `no_boots` | `no_*` | `178` | `0,7807` | `0,6240` | `0,7975` | `0,7079` | `0,7500` | `0,7210` | `0,5489` | `0,8538` | `0,6236` |
| `no_vest` | `no_*` | `130` | `0,7600` | `0,4990` | `0,8614` | `0,6692` | `0,7532` | `0,7027` | `0,4629` | `0,8681` | `0,6077` |

*(Catatan: Pada threshold tinggi `0,70` di tabel sweep validation [threshold_sweep.csv](outputs/artifacts/evaluation/validation/val/variant/threshold_sweep.csv), `precision` untuk `no_goggle` bernilai `N/A` karena `TP + FP = 0`, tidak ada prediksi yang lolos ambang batas tersebut.)*

### Analisis irisan ukuran objek, konflik pasangan, dan telaah kualitatif
1. **Perbandingan objek kecil vs besar ([slice_metrics.json](outputs/artifacts/evaluation/holdout/holdout/variant/slice_metrics.json)):**
   - Pada irisan **box kecil** (`area < 0,25%` luas gambar, **`n=1.129` box** pada holdout), recall `variant` (`960px`) mencapai **`54,21%`** (`612/1.129`), meningkat `+6,82` poin persentase dibanding `baseline` (`640px`, **`47,39%`**, `535/1.129`).
   - Pada irisan **box lebih besar** (`area >= 0,25%`, **`n=1.832` box**), recall `variant` mencapai **`96,07%`** (`1.760/1.832`) vs `baseline` **`94,81%`** (`1.737/1.832`).
   - Dampak resolusi paling terasa pada kelas berfitur wajah/tangan kecil: `no_goggle` (`95,95%` box kecil di dataset) naik AP50 dari `0,2506` ke `0,4915`, sedangkan `no_vest` yang berukuran lebih besar tetap lebih mudah dikenali (`AP50 = 0,7600`).
2. **Konflik 5 pasangan APD vs `no_*` ([pair_conflicts.csv](outputs/artifacts/evaluation/holdout/holdout/variant/pair_conflicts.csv)):**
   - Pada `variant` ditemukan **`31` konflik tumpang tindih** (`IoU >= 0,30`, turun `46,6%` dari `58` konflik pada `baseline`): `boots/no_boots` (`14`), `vest/no_vest` (`7`), `gloves/no_gloves` (`4`), `helmet/no_helmet` (`3`), `goggles/no_goggle` (`3`).
   - Pemeriksaan overlay pada folder `outputs/artifacts/evaluation/holdout/holdout/variant/conflict_overlays/` (misalnya `val__source-00f1fbfd9c8193a3c5a071512cf8c0a7_conflict.jpg` dengan `boots 0,59` & `no_boots 0,45` di `IoU=0,973`, serta `val__source-38d248f0e2100035cc7c30a81392baa8_conflict.jpg` dengan `helmet 0,40` & `no_helmet 0,42` di `IoU=0,970`) mengonfirmasi bahwa **keduanya merujuk pada bagian tubuh yang tepat sama**. Hal ini terjadi karena NMS kelas-terpisah tidak menekan label berlawanan saat tekstur sepatu kerja atau pencahayaan kepala tampak ambigu.
3. **Batas visibilitas & telaah kualitatif ([error_cases.json](outputs/artifacts/evaluation/holdout/holdout/variant/error_cases.json)):**
   - *Batas visibilitas / oklusi:* Pada bidikan jarak jauh stadion/area luas (`val__source-560a65e44fe956bc3c118c607d5f8c05`), pekerja berukuran hanya belasan piksel sehingga `22` dari `37` box kecil terlewat (`FN=22`, `TP=15`). Demikian pula tangan yang terhalang tubuh atau kaki di tepi gambar menyebabkan `FN` pada `boots` (`127`) dan `gloves` (`81`), meski secara aturan anotasi bagian yang teroklusi penuh tidak boleh dilabeli `no_*`.
   - *False Positive latar & duplikasi:* Pada `val__source-ab1fb85dccb8e6325a99fca62a476ef7` (`FP=11`), refleksi/bayangan pakaian dan area wajah pekerja jarak menengah memicu salah klasifikasi `no_*` dan kotak ganda ber-IoU rendah.
   - *Konsekuensi bagi peninjauan manusia:* **False Negative** pada kelas `no_*` berisiko membuat pelanggaran APD (seperti pekerja tanpa helm atau kacamata di area berisiko) lolos dari daftar tinjauan prioritas, sedangkan **False Positive** (termasuk konflik pasangan `boots/no_boots`) menambah beban verifikasi visual operator dan dapat menurunkan kepercayaan jika ambang batas disetel terlalu rendah.

### Temuan visualisasi wajib PNG (`outputs/visualizations/`)
Seluruh 5 grafik telah dibuat ulang dari artefak tersimpan via `run.py visualize`, dibuka, dan diverifikasi kesesuaiannya:
- [01_class_distribution.png](outputs/visualizations/01_class_distribution.png): Memverifikasi konsistensi proporsi `train` (`638` gbr), `val` (`160` gbr), dan `holdout` (`200` gbr) pada ketiga kelompok kelas (`APD`, `no_*`, dan `Konteks`), dengan `boots` (`2.482` box valid tersisa) dan `Person` (`2.441`) sebagai kelas terbanyak serta `no_goggle` (`346`) dan `forklift` (`348`) paling jarang.
- [02_box_size_distribution.png](outputs/visualizations/02_box_size_distribution.png): Menunjukkan `95,95%` box `no_goggle`, `60,89%` `no_helmet`, `60,27%` `no_gloves`, dan `49,24%` `helmet` memiliki luas `< 0,25%` luas gambar, jauh lebih kecil dibanding `forklift` (`2,59%` kecil) dan `Person` (`21,96%` kecil).
- [03_training_curves.png](outputs/visualizations/03_training_curves.png): Memperlihatkan penurunan train & validation loss yang stabil selama 35 epoch tanpa overfitting, dengan `variant` (`960px`) unggul konsisten atas `baseline` (`640px`) sejak epoch ke-1 hingga puncak epoch 35.
- [04_holdout_metrics.png](outputs/visualizations/04_holdout_metrics.png): Menampilkan keunggulan merata `variant` pada seluruh 12 kelas di holdout (`N=200` gbr, `2.961` box) beserta lonjakan precision dan recall 5 kelas `no_*` (khususnya `no_goggle` dan `no_gloves`).
- [05_prediction_examples.png](outputs/visualizations/05_prediction_examples.png): Menyajikan perbandingan ground truth vs prediksi holdout pada kasus akurat (`val__ultralytics-ppe-nov2026-024`, `TP=52/61`), kasus APD kecil/jarak jauh (`val__source-560a65e44fe956bc3c118c607d5f8c05`, `FN=22`), dan kasus salah deteksi `no_*` (`val__source-ab1fb85dccb8e6325a99fca62a476ef7`, `FP=11`).

---

## 5. Reproduksi dan artefak

### Perintah reproduksi dari root proyek
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py audit --config configs/project.yaml
.\.venv\Scripts\python.exe run.py prepare --config configs/project.yaml
.\.venv\Scripts\python.exe run.py train --config configs/project.yaml --experiment baseline --run-id smoke-01 --smoke-test
.\.venv\Scripts\python.exe run.py train --config configs/project.yaml --experiment baseline --run-id baseline-01
.\.venv\Scripts\python.exe run.py train --config configs/project.yaml --experiment variant --run-id variant-01
.\.venv\Scripts\python.exe run.py evaluate --config configs/project.yaml --phase validation --runs baseline-01 variant-01
.\.venv\Scripts\python.exe run.py evaluate --config configs/project.yaml --phase holdout --protocol outputs/artifacts/evaluation/protocol.json
$gambarUji = 'dataset/raw/construction-ppe/construction-ppe/images/train/source-012007571544d108ad62099e53b8a827.jpg'
.\.venv\Scripts\python.exe run.py predict --protocol outputs/artifacts/evaluation/protocol.json --input $gambarUji --output outputs/artifacts/predictions/sample
.\.venv\Scripts\python.exe run.py visualize --protocol outputs/artifacts/evaluation/protocol.json
```

### Verifikasi CLI inferensi ([verification.csv](outputs/artifacts/predictions/verification.csv))
Pengujian dari proses Python terpisah mencakup 5 skenario wajib: input tunggal valid ([sample/summary.json](outputs/artifacts/predictions/sample/summary.json), [sample overlay](outputs/artifacts/predictions/sample/overlays/source-012007571544d108ad62099e53b8a827_overlay.png)), folder campuran valid + rusak + format tak didukung + nama kembar di subdirektori ([mixed_folder_test/file_statuses.csv](outputs/artifacts/predictions/mixed_folder_test/file_statuses.csv)), path tidak ditemukan (`exit=1`), file rusak tunggal (`exit=1`), dan prediksi kosong pada salinan protokol uji ber-threshold `0,99` ([empty_pred_test JSON](outputs/artifacts/predictions/empty_pred_test/json/source-00f1fbfd9c8193a3c5a071512cf8c0a7.json) dengan `"detection_count": 0` dan `"detections": []`).

### Menjalankan aplikasi Streamlit dan screenshot halaman
Aplikasi peninjauan dark mode ([app/app.py](app/app.py), konfigurasi tema [.streamlit/config.toml](.streamlit/config.toml)) menggunakan checkpoint dan preprocessing letterbox yang sama dengan CLI. Jalankan dari root proyek:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/app.py --theme.base dark
```

Inventaris 3 halaman dan screenshot PNG full-page yang telah diperiksa:
1. **Halaman 1 — Inspeksi Foto (Inferensi):** Unggah foto / pilih sampel holdout, filter kelompok/kelas, slider confidence, overlay resolusi asli, tabel kotak lengkap, dan ekspor JSON -> [01_inspeksi_foto.png](outputs/screenshots/01_inspeksi_foto.png)
2. **Halaman 2 — Evaluasi & Perbandingan Model:** Ringkasan `baseline` vs `variant`, metrik per kelas holdout, serta grafik pelatihan & holdout -> [02_evaluasi_model.png](outputs/screenshots/02_evaluasi_model.png)
3. **Halaman 3 — Audit Data & Visualisasi:** Ringkasan audit, rekonsiliasi split & SHA-256, grafik distribusi & contoh prediksi, serta log `issues.csv` -> [03_audit_visualisasi.png](outputs/screenshots/03_audit_visualisasi.png)

### Tautan artefak utama
- Konfigurasi & CLI: [configs/project.yaml](configs/project.yaml), [run.py](run.py), [requirements.txt](requirements.txt)
- Data & Audit: [audit.json](outputs/artifacts/data/audit.json), [issues.csv](outputs/artifacts/data/issues.csv), [duplicate_candidates.csv](outputs/artifacts/data/duplicate_candidates.csv), [repaired_boxes.json](outputs/artifacts/data/repaired_boxes.json), [splits.csv](outputs/artifacts/data/splits.csv), [prepare_summary.json](outputs/artifacts/data/prepare_summary.json), [prepared/data.yaml](outputs/artifacts/data/prepared/data.yaml)
- Run Pelatihan: [smoke-01/run_metadata.json](outputs/artifacts/runs/smoke-01/run_metadata.json), [baseline-01/run_metadata.json](outputs/artifacts/runs/baseline-01/run_metadata.json), [baseline-01/results.csv](outputs/artifacts/runs/baseline-01/results.csv), [baseline-01/weights/best.pt](outputs/artifacts/runs/baseline-01/weights/best.pt), [variant-01/run_metadata.json](outputs/artifacts/runs/variant-01/run_metadata.json), [variant-01/results.csv](outputs/artifacts/runs/variant-01/results.csv), [variant-01/weights/best.pt](outputs/artifacts/runs/variant-01/weights/best.pt)
- Evaluasi & Protokol: [protocol.json](outputs/artifacts/evaluation/protocol.json), [holdout_comparison.json](outputs/artifacts/evaluation/holdout_comparison.json), [validation/variant/metrics.json](outputs/artifacts/evaluation/validation/val/variant/metrics.json), [holdout/variant/metrics.json](outputs/artifacts/evaluation/holdout/holdout/variant/metrics.json), [holdout/variant/per_class_metrics.csv](outputs/artifacts/evaluation/holdout/holdout/variant/per_class_metrics.csv), [holdout/variant/pair_conflicts.csv](outputs/artifacts/evaluation/holdout/holdout/variant/pair_conflicts.csv), [holdout/variant/predictions.json](outputs/artifacts/evaluation/holdout/holdout/variant/predictions.json)
- Inferensi & Visualisasi: [verification.csv](outputs/artifacts/predictions/verification.csv), [sample/summary.json](outputs/artifacts/predictions/sample/summary.json), [01_class_distribution.png](outputs/visualizations/01_class_distribution.png), [02_box_size_distribution.png](outputs/visualizations/02_box_size_distribution.png), [03_training_curves.png](outputs/visualizations/03_training_curves.png), [04_holdout_metrics.png](outputs/visualizations/04_holdout_metrics.png), [05_prediction_examples.png](outputs/visualizations/05_prediction_examples.png)

# Pengenalan Pola Karakter "A" dengan Perceptron (MATLAB)

Implementasi perceptron satu-lapis untuk **mengenali pola masukan yang menyerupai huruf "A"** (Kasus 2 — mata kuliah Kecerdasan Buatan Hybrid / Jaringan Syaraf Tiruan).

- **Nama:** Ikrar Gempur Tirani
- **NIM:** D121231015

## Deskripsi
Terdapat 6 pola masukan berukuran 9×7 (total **63 unit masukan** + 1 bias). Karakter `#` = +1, `.` = −1. Pola **1 dan 4** menyerupai huruf "A" → target **+1**; pola lainnya (B dan C) → target **−1**.

Parameter pelatihan:
- Bobot awal `w = 0`, bias `b = 0`
- Learning rate `alpha = 1`
- Threshold `theta = 0,5`
- Fungsi aktivasi tiga nilai: `+1` jika `net > 0,5`, `−1` jika `net < −0,5`, `0` selainnya
- Aturan update (hanya bila `y ≠ t`): `w := w + alpha*t*x`, `b := b + alpha*t`

## Cara menjalankan
```matlab
>> perceptron_polaA
```
Berjalan di MATLAB maupun GNU Octave tanpa toolbox tambahan.

## Berkas
| Berkas | Keterangan |
|--------|------------|
| `perceptron_polaA.m` | Skrip utama (definisi pola, pelatihan, pengujian, visualisasi) |
| `bobot_perceptron.mat` | Bobot akhir hasil pelatihan (dibuat otomatis) |

## Ringkasan hasil
- Pelatihan **konvergen pada epoch ke-2**.
- **Akurasi 6/6 (100%)** pada pola pelatihan.
- Tahan derau: pola "A" tetap dikenali walau beberapa piksel dibalik.

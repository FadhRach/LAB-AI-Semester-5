# Laporan Update Lab Sesi 7-10

Periode: 29 November - 9 Desember 2026

Notebook sesi 7 sampai 10 untuk kedua lab sudah dilengkapi dan dijalankan sampai habis di MacBook M1 (conda env `ai-core`). Sesi 1-6 tidak disentuh. Referensi utama: repo teman (`ddrlve/LAB-AI-Semester-5`). Kodenya ditulis ulang supaya lebih pendek dan mudah dihafal, plus beberapa bug dari kode referensi ikut dibenerin.

## Ringkasan per notebook

### Lab Deep Learning

| Notebook | Materi | Hasil run |
|---|---|---|
| `labdlpt7` | RBM (Contrastive Divergence CD-1), rekonstruksi gambar kuda 64x64 | Loss MSE 0.085 → 0.067 (50 epoch), test 0.076 |
| `labdlpt8` | VAE: encoder, reparameterization trick, KL divergence | Total loss turun dari sekitar 27.700 ke 22.000-23.000 per gambar, KL stabil di sekitar 160 |
| `labdlpt9` | DCGAN: generator, discriminator, `train_step` | 10 epoch, G loss 0.80 dan D loss 1.30 (seimbang), gambar mulai berbentuk tangan |
| `labdlpt10` | Self-supervised next-token prediction pakai Transformer | Test accuracy 0.60, bisa generate "Winter is not a man ." |

### Lab Speech Recognition

| Notebook | Materi | Hasil run |
|---|---|---|
| `labsrpt7` | HMM-GMM part 1: STFT, peak finding, forward-backward | 105 audio jadi observasi `(105, 6, 216)` |
| `labsrpt8` | HMM-GMM part 2: EM, 1 model per kata, klasifikasi | Akurasi test 95.24% (21 audio test, 7 kata) |
| `labsrpt9` | STT pakai Wav2Vec2 + TTS pakai gTTS | Pidato 43 detik ketranskrip, 4 file mp3 (EN-AU, EN-UK, FR, ID), tes TTS ke STT cocok |
| `labsrpt10` | CNN di spectrogram Mini Speech Commands + export model | Test accuracy 0.83 |

## Bug yang dibenerin dari kode referensi

- RBM (DL7): weight awal `tf.zeros` bikin semua hidden neuron sama persis, jadi loss diem di 0.3379 selama 200 epoch. Diganti random normal kecil.
- VAE (DL8): `call()` sudah pakai sigmoid sebelum masuk loss `..._with_logits`, jadi sigmoid kepakai dua kali. `GradientTape` dobel. Hasil `clip_by_norm` dibuang. Learning rate 0.001 bikin KL jadi `nan`, jadi diturunin ke 0.0001.
- GAN (DL9, notebook lama lu): assert shape salah (`128` padahal `256`), loop dataset cuma baca folder kelas terakhir, `cross_entropy` belum didefinisikan.
- Transformer (DL10): rumus positional encoding salah (`sin(position + angle)`), tidak ada causal mask (model bisa nyontek token target, makanya akurasi temen 0.75), dan prediksi diambil di index padding.
- HMM-GMM (SR8): ukuran `expected_mu` salah, `_stochasticize` tanpa `keepdims`, gamma frame terakhir salah index, label pakai `set()` yang urutannya acak. Akurasi naik dari 38.89% ke 95.24%.
- CNN (SR10): `ExportModel` return variabel global `prediction`, bukan `result`.

## Yang perlu lu perhatiin

1. **`sign_mnist` (DL9) cuma ada di laptop lu**, tidak ikut ke GitHub karena ukurannya 101 MB. Kalau clone di laptop lain, ambil lagi dari aslab atau Kaggle (lihat README).
2. **Audio HMM versi aslab ada 14 kata.** Di repo cuma ada 7 kata buah (dataset asli, sumbernya mirror GitHub). Kalau punya folder 7 kata tambahannya (book, cat, dog, eye, fast, god, human), taruh di `LAB-SpeechRecognition/dataset/Audio/`.
3. OneDrive: folder repo ada di OneDrive, dan 7.463 file `sign_mnist` sempat berstatus "online-only". Akibatnya notebook GAN macet waktu baca gambar. Klik kanan folder `dataset` lalu pilih **Always Keep on This Device** biar ga kejadian lagi.
4. `tensorflow-metal`: CNN di SR10 ga belajar dengan benar di GPU Mac (test acc 0.70, loss nyangkut). Di CPU hasilnya 0.83, jadi notebook itu dipaksa pakai CPU.
5. Belum di-push. Ada 11 commit lokal, satu per hari dari 29 Nov sampai 9 Des. Jalankan `git push` sendiri kalau sudah dicek.

## Materi yang paling penting buat dipelajari

- DL 7-8: alur CD-1 (v0 → h0 → v1 → h1, lalu update W), reparameterization trick, rumus KL divergence.
- DL 9: kenapa data GAN di-scale ke -1..1 (output tanh), dan isi loss generator vs discriminator.
- DL 10: cara bikin pasangan input/target dengan geser 1 token, causal mask, positional encoding.
- SR 7-8: STFT → peak → observasi, forward algorithm buat skor log-likelihood, klasifikasi pakai argmax skor tiap model.
- SR 10 (keluar di quiz tahun lalu): load audio, spectrogram, susunan layer CNN, training, evaluasi akurasi + confusion matrix.

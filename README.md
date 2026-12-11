<p align="center">
  <img src="assets/banner.svg" alt="Lab AI Semester 5" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white" alt="Jupyter">
  <img src="https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white" alt="TensorFlow">
  <img src="https://img.shields.io/badge/PyTorch-torchaudio-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/%F0%9F%A4%97-Transformers-FFD21E" alt="Transformers">
  <img src="https://img.shields.io/badge/progress-sesi%2010%2F12-22c55e" alt="Progress">
</p>

# Lab AI Semester 5

Kumpulan notebook praktikum **Lab Deep Learning** dan **Lab Speech Recognition** semester 5 BINUS.
Satu notebook = satu sesi. Semua notebook sudah dijalankan sampai habis, jadi output, grafik, dan audionya bisa langsung dilihat tanpa run ulang.

## Progress

### Lab Deep Learning

| Sesi | Topik silabus | Notebook | Isi | Status |
|:---:|---|---|---|:---:|
| 1 | Neural Network Foundation | `labdlpt1` | Single & Multi Layer Perceptron | ✅ |
| 2 | Regression and Classification | `labdlpt2` | Linear regression pakai neural network | ✅ |
| 3 | Convolutional Neural Networks | `labdlpt3` | Klasifikasi gambar Boot/Sandal/Shoe | ✅ |
| 4 | Word Embeddings | `labdlpt4` | Pemrosesan teks / embedding | ✅ |
| 5 | Recurrent Neural Networks | `labdlpt5` | Sequence model | ✅ |
| 6 | Transformer (Quiz 1) | `labdlpt6`, `latihanquizpt1/` | Transformer + latihan quiz | ✅ |
| 7 | Unsupervised Learning | `labdlpt7` | Restricted Boltzmann Machine, rekonstruksi gambar kuda | ✅ |
| 8 | Autoencoders | `labdlpt8` | Variational Autoencoder (VAE), rekonstruksi + generate gambar | ✅ |
| 9 | Generative Models | `labdlpt9` | DCGAN di Sign Language MNIST | ✅ |
| 10 | Self Supervised Learning | `labdlpt10` | Transformer next-token prediction, naskah Game of Thrones | ✅ |
| 11 | Reinforcement Learning | | | ⬜ |
| 12 | Graph Neural Networks | | | ⬜ |

### Lab Speech Recognition

| Sesi | Topik silabus | Notebook | Isi | Status |
|:---:|---|---|---|:---:|
| 1 | Introduction to Python | `labsrpt1` | Dasar Python & sinyal audio | ✅ |
| 2 | Audio and Audio Library | `labsrpt2`, `labsrpt2ASR` | Load & olah audio | ✅ |
| 3 & 4 | MFCC, HMM-GMM | `labsrpt3&4` | FFT, windowing, spektrum | ✅ |
| 5 | Wav2Vec | `labsrpt5` | Torchaudio + Wav2Vec | ✅ |
| 6 | Quiz 1 | `latihanquiz`, `latihanquizpt1/` | Latihan quiz augmentasi audio | ✅ |
| 7 | Speech to Text | `labsrpt7` | HMM-GMM part 1: STFT, peak feature, forward-backward | ✅ |
| 8 | Text to Speech | `labsrpt8` | HMM-GMM part 2: EM training, klasifikasi 7 kata (akurasi 95%) | ✅ |
| 9 | Speaker Recognition using CNN | `labsrpt9` | Speech-to-Text (Wav2Vec2) + Text-to-Speech (gTTS) | ✅ |
| 10 | Speaker Recognition using CNN | `labsrpt10` | CNN di spectrogram Mini Speech Commands | ✅ |
| 11 | Review | | | ⬜ |
| 12 | Final Exam | | | ⬜ |

> **Catatan:** urutan materi di kelas speech beda dengan silabus. HMM-GMM diajarin di sesi 7 dan 8, STT + TTS di sesi 9, CNN di sesi 10. Nama notebook ikut urutan di kelas.

## Dataset

Dataset kecil ikut di-commit. Dataset besar di-*gitignore*: notebook download sendiri waktu pertama kali jalan, kecuali satu yang harus diambil manual.

| Dataset | Dipakai di | Ukuran | Cara dapat |
|---|---|---:|---|
| `LAB-DeepLearning/dataset/horses/` | DL 7, DL 8 | 80 MB | Otomatis (Horse or Human, gambar kuda saja) |
| `LAB-DeepLearning/dataset/sign_mnist/` | DL 9 | 101 MB | ⚠️ **Manual**, lihat di bawah |
| `LAB-DeepLearning/dataset/Game_of_Thrones_Script.csv` | DL 10 | 2.9 MB | Sudah ada di repo |
| `LAB-SpeechRecognition/dataset/Audio/` | SR 7, SR 8 | 1.1 MB | Sudah ada di repo (7 kata buah x 15 rekaman) |
| `LAB-SpeechRecognition/dataset/george_w_bush.flac` | SR 9 | 4.2 MB | Sudah ada di repo |
| `LAB-SpeechRecognition/dataset/mini_speech_commands/` | SR 10 | 182 MB | Otomatis (TensorFlow) |

> [!WARNING]
> **`sign_mnist` harus di-download manual.** Minta ke aslab, atau ambil *Sign Language MNIST* di Kaggle, lalu susun jadi `dataset/sign_mnist/train/<huruf>/*.jpg` dan `dataset/sign_mnist/test/<huruf>/*.jpg`.

> [!NOTE]
> **Audio HMM-GMM versi aslab punya 14 kata** (7 buah + book, cat, dog, eye, fast, god, human). Repo ini cuma punya 7 kata buah. Kalau punya folder dari aslab, taruh di `LAB-SpeechRecognition/dataset/Audio/`. Kodenya otomatis baca semua folder kata.

## Setup

Dites di MacBook M1 (8 GB) pakai conda env `ai-core`. Kalau `tensorflow-metal` terpasang, DL 9 dan DL 10 jalan lebih cepat di GPU Apple. SR 10 sengaja dipaksa pakai CPU karena di GPU Metal training CNN-nya ga konvergen.

```bash
conda create -n ai-core python=3.10
conda activate ai-core
pip install -r requirements.txt
jupyter notebook
```

Jalanin notebook dari folder tempat notebook itu berada (`LAB-DeepLearning/` atau `LAB-SpeechRecognition/`), karena semua path dataset relatif ke folder itu.

## Struktur Folder

```
Lab AI Semester 5/
├── LAB-DeepLearning/
│   ├── labdlpt1.ipynb ... labdlpt10.ipynb
│   ├── latihanquizpt1/          # latihan quiz 1
│   └── dataset/
├── LAB-SpeechRecognition/
│   ├── labsrpt1.ipynb ... labsrpt10.ipynb
│   ├── latihanquiz.ipynb
│   ├── latihanquizpt1/          # latihan quiz 1 + contoh kode aslab
│   ├── output/                  # hasil gTTS (sesi 9)
│   └── dataset/
├── LAPORAN_UPDATE.md            # ringkasan update sesi 7-10
├── requirements.txt
└── assets/banner.svg
```

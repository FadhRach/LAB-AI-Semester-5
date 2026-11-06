<p align="center">
  <img src="assets/banner.svg" alt="Lab AI Semester 5" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white" alt="Jupyter">
  <img src="https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white" alt="TensorFlow">
  <img src="https://img.shields.io/badge/PyTorch-torchaudio-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
</p>

# Lab AI Semester 5

Kumpulan notebook praktikum Lab AI semester 5 di BINUS.

## Struktur Project

```text
Lab AI Semester 5/
├── assets/
│   └── banner.svg
├── LAB-DeepLearning/
│   ├── labdlpt1.ipynb … labdlpt6.ipynb   # notebook per sesi
│   ├── dataset/
│   │   ├── churn.csv
│   │   ├── weatherHistory.csv
│   │   └── Deep Learning Sesi 1-4/        # slide & materi
│   └── latihanquizpt1/
│       ├── quiz*.ipynb                     # latihan quiz DL
│       └── dataset/                        # Broccoli, Carrot, Cucumber, Tomato (500 img/kelas)
├── LAB-SpeechRecognition/
│   ├── labsrpt1.ipynb … labsrpt5.ipynb   # notebook per sesi
│   ├── latihanquiz.ipynb
│   ├── dataset/                            # sampel .wav
│   └── latihanquizpt1/
│       ├── quiz*.ipynb, latihan1.ipynb     # latihan quiz augmentasi
│       ├── *.wav                           # output augmentasi
│       └── example_code/
└── README.md
```

## Isi

### LAB-DeepLearning
| File | Topik |
|------|-------|
| `labdlpt1.ipynb` | Single & Multi Layer Perceptron |
| `labdlpt2.ipynb` | Linear Regression pakai Neural Network |
| `labdlpt3.ipynb` | Klasifikasi gambar (Keras) |
| `labdlpt4.ipynb`, `labdlpt5.ipynb` | Pemrosesan teks / sequence (`ind.txt`) |
| `labdlpt6.ipynb` | Sesi 6 |
| `latihanquizpt1/` | Latihan quiz DL 1 (dataset sayur: Broccoli, Carrot, Cucumber, Tomato) |
| `dataset/` | Dataset & materi per sesi (`churn.csv`, `weatherHistory.csv`, slide) |

### LAB-SpeechRecognition
| File | Topik |
|------|-------|
| `labsrpt1.ipynb` | Dasar sinyal audio (NumPy) |
| `labsrpt2.ipynb`, `labsrpt2ASR.ipynb` | Load & olah audio (librosa, pydub, torchaudio) |
| `labsrpt3&4.ipynb` | FFT, windowing, analisis spektrum (SciPy) |
| `labsrpt5.ipynb` | Torchaudio |
| `latihanquiz.ipynb` | Latihan quiz speech recognition |
| `latihanquizpt1/` | Latihan quiz: augmentasi audio (gain, fade in, pitch, speed, repeat) + contoh kode |
| `latihanquizpt1/example_code/` | Contoh kode dari asisten (`prac1`, `prac2`, `augmentation`, `full_augmentation`, `latihan_quiz`) |
| `dataset/` | Sampel audio `.wav` |

## Library
Python, Jupyter, TensorFlow/Keras, scikit-learn, pandas, NumPy, Matplotlib, librosa, pydub, torchaudio, SciPy.

## Setup

```bash
conda create -n ai-core python=3.11
conda activate ai-core
pip install -r requirements.txt
jupyter notebook
```

> `pydub` butuh **ffmpeg** untuk file selain `.wav` (`brew install ffmpeg` di macOS).

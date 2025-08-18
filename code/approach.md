# Voice Activity Detection (VAD) System Documentation

## 1. Introduction

This notebook implements a custom **Voice Activity Detection (VAD)
system** that combines insights from statistical models, weak
supervision, and compact deep learning architectures. 

The goal of this approach is for:
- **Noise robustness** via synthetic noisy data generation.
- **Efficiency** using a lightweight convolutional model.
- **Temporal stability** through smoothing techniques.

## 2. Datasets
We are going to use:
- **MUSAN** (noise, music, babble)\
- **LibriSpeech** (clean speech)

These provide a rich base of speech and noise for constructing training
examples, open sourced dataset, easy to use.

## 3. Data Synthesis for Frame-Level Labels

Inspired by weakly supervised approaches, we avoid costly manual frame
labeling by **synthetically mixing speech + noise**:

-   Mix **2-second clips** of speech with random MUSAN noise at varying
    **SNRs**.\
-   Randomly insert speech at different offsets within the clip.\
-   Optionally apply reverberation.

This produces **cheap, realistic, frame-level labels** suitable for
supervised training, addressing the cost and initialization problems
seen in older methods.


## 4. Model Architecture: Tiny DS-CNN

-   We implement a **DS-CNN (Depthwise Separable CNN)**, optimized for
    edge devices.\
-   Chosen because:
    -   Lighter than RNN/LSTM but still captures temporal structure.\
    -   Inspired by Apple's **personalized lightweight VAD** research,
        focusing on efficiency.

This balances the trade-off between robustness and real-time inference
cost.

## 5. Training Strategy

### 5.1 Loss Function with Boundary Reweighting

-   Standard cross-entropy is augmented with **boundary weights**.\
-   Frames at the **speech/non-speech boundaries** are emphasized more
    during training.\
-   Inspired by statistical smoothing and HMM transitions (Sohn 1999),
    this reduces clipping of word edges.

### 5.2 Optimization

-   Adam optimizer with scheduled learning rate decay.\
-   Trained on batches of synthetic noisy clips.


## 6. Temporal Smoothing

-   Implemented via a **post-processing smoother (VADSmoother)**.\
-   Similar to early **Markov-based smoothing** but simpler and
    lightweight.\
-   Reduces false alarms in silence and prevents premature cutoff of
    speech segments.


## 7. Inference

### 7.1 Offline Evaluation

-   Run VAD on a WAV file and visualize detected speech segments.\
-   Benchmarked on MUSAN+LibriSpeech mixes and unseen noisy recordings.

### 7.2 Real-Time Microphone Streaming

-   Demonstrated using **sounddevice**.\
-   Processes audio in streaming mode and outputs speech/non-speech
    decisions in real time.

## 8. Future Work

-   Integrate **speaker embeddings** for personalization.\
-   Explore **self-supervised features (wav2vec2, HuBERT)** to reduce
    data dependence.\
-   Extend to **multi-speaker diarization**.\
-   Evaluate on **real-world meeting/audio assistant datasets**.
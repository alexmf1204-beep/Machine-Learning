# Project 3 - Video script (Alejandro Martinez Ferreira)

## 0:00–0:35 — Title + 2 original WAVs

**Screen:** Show a simple title slide: “Can a U-Net Make a Sad Voice Sound Happier?” and your name. Open samples/example_02/. Play 01_SAD_original.wav for 3 seconds and 04_real_HAPPY.wav for 3 seconds.

**Say:**

Hi, I'm Alejandro Martinez Ferreira, and this is my final Machine Learning project. I started with a question about public speaking: can the exact same sentence sound different just because of the emotion? My goal was not to make speech from text. I wanted to take a real sad recording and make it sound happier, while keeping the words and the speaker. These two clips show the kind of difference I wanted to learn.

## 0:35–1:15 — CREMA-D dataset + sample pair

**Screen:** Show the CREMA-D GitHub page briefly or a plain slide with 329 pairs, 231/47/51. Show the files 01_SAD_original and 04_real_HAPPY in one example folder.

**Say:**

I used the CREMA-D dataset. It has actors saying short sentences with different emotions. I chose sad and happy clips where the same actor says the same sentence. That made it possible to compare two ways of saying exactly the same words. After preprocessing, I had 329 usable pairs. I put 231 in training, 47 in validation and 51 in test. I separated the actors between the groups so the model was evaluated on voices it had never trained on.

## 1:15–2:05 — Notebook feature extraction and model diagram

**Screen:** Show the Colab cells for preprocessing and U-Net, then the one-line pipeline: SAD WAV → Mel spectrogram/F0/energy → 1D U-Net → predicted pitch changes → PSOLA → edited WAV.

**Say:**

The first step was to convert the audio into numerical features. I extracted a Mel spectrogram, which shows how the frequencies change, as well as pitch and energy. I also used DTW to align the sad and happy recordings because the speed of the sentence is not always the same. Then I built a small one-dimensional U-Net in PyTorch. It learns changes in the pitch curve during the sentence. One important detail is that my U-Net takes a spectrogram as an input, but it does not generate a new spectrogram. Instead it predicts pitch corrections that are applied to the original recording using PSOLA. That helped me keep a more natural voice.

## 2:05–2:55 — Training curve and three approaches

**Screen:** Show figures/training_curve.png; then a plain slide with 3 numbered words: Original / Fixed pitch / U-Net. No complex chart needed.

**Say:**

I trained the network with Adam and a Smooth L1 loss, and used validation to decide when to stop. In the final run training stopped after seven epochs. To see whether the neural network was actually useful, I compared three methods. The first did nothing to the sad recording. The second increased all the pitch values by 2.5 semitones, which I calculated from the training set. The third used the same average increase, but also added the small local changes predicted by the U-Net. Using the same average shift and the same PSOLA method made the comparison fairer.

## 2:55–4:05 — Show numbers, then 4 WAV clips

**Screen:** Put on screen: No change 3.224 / fixed shift 2.505 / U-Net 2.469. Show figures/pitch_curve.png. Then play 01, 02, 03, 04 from samples/example_02, 3-4 seconds each (~16 seconds total).

**Say:**

Now the results. I used mean absolute error in semitones on 51 test pairs. Leaving the pitch unchanged gave an error of 3.224. The fixed pitch method reached 2.505, and my U-Net reached 2.469. So the neural network was about 1.4 percent better, but that's quite a small difference. The error in the local shape of the pitch curve also went down, from 2.001 to 1.965. On this graph you can see that most of the change still comes from raising the pitch, and the U-Net only adds small variations. Here is one example: first the original sad voice, then the fixed shift, then the U-Net result, and finally the real happy recording.

## 4:05–5:00 — Simple conclusions slide + GitHub link

**Screen:** On screen: “Small numerical improvement / No proven listening advantage / Pitch is not the whole emotion”. Show the GitHub repo homepage link when published.

**Say:**

My conclusion is that the U-Net learned something about intonation, but the improvement over a simple method was very limited. I did not run a full listening survey, so I can't honestly say the model is clearly making people sound happier. The audio is also not the same as a real happy recording. Emotion depends on more than pitch: there is timing, intensity, pauses and the quality of the voice. What I did achieve was a complete experiment with paired data, a neural network, unseen speakers and a fair baseline. The main thing I learned is that lower error in a model does not automatically mean a better result for the listener. If I continued this project, I would include rhythm and voice quality and test the output with more listeners. Thank you.

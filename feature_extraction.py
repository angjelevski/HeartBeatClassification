import matplotlib.pyplot as plt
from scipy import signal
from scipy.io import wavfile
from pcg_features import find_pcg_features_from_spectrogram
import csv
import os
import time
import librosa
import numpy as np

if __name__ == '__main__':

    csv_file_path = "data.csv"

    with open(csv_file_path, mode='a', newline='') as data_file:
        writer = csv.writer(data_file)

        features = ['heart_rate', 'num_cycles', 'dominant_frequency', 'cycle_durations_diff', 'anomaly']
        writer.writerow(features)

        start_time = time.time()
        audio_files_dir = "audio_files"
        for file_name in os.listdir(audio_files_dir):
            if file_name.startswith("N-"):
                anomaly = 'N'
            elif file_name.startswith("AS-"):
                anomaly = 'AS'
            elif file_name.startswith("MR-"):
                anomaly = 'MR'
            elif file_name.startswith("MS-"):
                anomaly = 'MS'
            elif file_name.startswith("MVP-"):
                anomaly = 'MVP'
            else:
                anomaly = 'O'

            sample_rate, samples = wavfile.read(audio_files_dir + "/" + file_name)
            frequencies, times, spectrogram = signal.spectrogram(samples, sample_rate)

            pcg = find_pcg_features_from_spectrogram(spectrogram, sample_rate)
            # print(pcg)

            writer.writerow([pcg[features[0]], pcg[features[1]], pcg[features[2]], pcg[features[3]], anomaly])

    end_time = time.time()
    exec_time = end_time - start_time
    print(exec_time)

    # sample_rate, samples = wavfile.read('audio_files/N-998.wav')
    # frequencies, times, spectrogram = signal.spectrogram(samples, sample_rate)
    # pcg = find_pcg_features_from_spectrogram(spectrogram, sample_rate)
    #
    # print(pcg)
    #MFCC
    # signal, Fs = librosa.load('audio_files/N-990.wav', sr=None)
    # mfcc = librosa.feature.mfcc(y=signal, sr=Fs, n_mfcc=16, n_fft=int(0.03 * Fs), hop_length=int(Fs / 8))
    # print(mfcc)
    # mfcc = mfcc.reshape(1, -1)
    # print(mfcc)
    # plt.plot(mfcc)
    # plt.show()
    # S = librosa.feature.melspectrogram(y=signal, sr=Fs, n_mels=128,
    #
    #                                    fmax=8000)
    # fig, ax = plt.subplots(nrows=2, sharex=True)
    #
    # img = librosa.display.specshow(librosa.power_to_db(S, ref=np.max),
    #
    #                                x_axis='time', y_axis='mel', fmax=8000,
    #
    #                                ax=ax[0])
    #
    # fig.colorbar(img, ax=[ax[0]])
    #
    # ax[0].set(title='Mel spectrogram')
    #
    # ax[0].label_outer()
    #
    # img = librosa.display.specshow(mfcc, x_axis='time', ax=ax[1])
    #
    # fig.colorbar(img, ax=[ax[1]])
    #
    # ax[1].set(title='MFCC')
    #
    # fig.show()
    # print(mfcc.flatten())

        # print(f'sample rate: {sample_rate}')
        # plt.pcolormesh(times, frequencies, spectrogram)
        # plt.imshow(spectrogram)
        # plt.ylabel('Frequency [Hz]')
        # plt.xlabel('Time [sec]')
        # plt.show()

    # plt.plot(pcg['spectrum'])
    # plt.show()



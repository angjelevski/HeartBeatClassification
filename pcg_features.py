import numpy as np
from scipy.signal import find_peaks, find_peaks_cwt


def find_pcg_features_from_spectrogram(spectrogram, sample_rate):
    """
    Extract PCG features from a given spectrogram.

    Parameters:
    - spectrogram: 2D array representing the spectrogram of the audio signal.
    - sample_rate: The sampling rate of the audio signal.

    Returns:
    - pcg_features: A dictionary containing extracted PCG features.
    """

    # Sum along the time axis to get the spectrum
    spectrum = np.sum(spectrogram, axis=0)

    max_height = max(spectrum)
    # Find peaks in the spectrum
    peaks, _ = find_peaks(spectrum, height=0.15*max_height)

    # Calculate the duration of each cardiac cycle
    cycle_durations = np.diff(peaks)*600 / sample_rate
    cycle_durations_diff = sum(np.abs(np.diff(cycle_durations)))
    # Calculate the heart rate in beats per minute
    heart_rate = 60 / (np.mean(cycle_durations))

    # Additional features based on the spectrogram
    average_spectrum = np.mean(spectrogram, axis=0)
    max_frequency_index = np.argmax(average_spectrum)
    dominant_frequency = max_frequency_index * (sample_rate / spectrogram.shape[1])

    # Create a dictionary to store the features
    pcg_features = {
        'heart_rate': heart_rate,
        'cycle_durations': cycle_durations,
        'cycle_durations_diff': cycle_durations_diff,
        'num_cycles': len(cycle_durations),
        'dominant_frequency': dominant_frequency,
        'peaks': peaks,
        'spectrum': spectrum
    }

    return pcg_features


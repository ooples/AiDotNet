using AiDotNet.Models.Options;
using AiDotNet.Onnx;

namespace AiDotNet.Audio.MusicAnalysis;

/// <summary>
/// Configuration options for the Basic Pitch multi-pitch detection model.
/// </summary>
/// <remarks>
/// <para>
/// Basic Pitch (Bittner et al., 2022) from Spotify is a lightweight neural network for
/// polyphonic music transcription. It detects note onsets, offsets, and pitch for multiple
/// simultaneous notes, producing MIDI-like output from audio. Unlike monophonic pitch detectors
/// (CREPE), Basic Pitch handles chords and polyphonic music.
/// </para>
/// <para>
/// <b>For Beginners:</b> Basic Pitch turns audio of music into "sheet music" data. It can
/// detect multiple notes playing at the same time (like a piano chord), when each note starts
/// and stops, and what pitch each note is. The output is similar to MIDI - a list of
/// (start_time, end_time, pitch, velocity) for every detected note.
/// </para>
/// </remarks>
public class BasicPitchOptions : ModelOptions
{
    #region Audio Preprocessing

    /// <summary>
    /// Gets or sets the expected audio sample rate in Hz.
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("The constant-Q transform of audio reads it; Predict and Train take that transform as their input. BasicPitchPaperTests.AudioAndNoteOptions_ChangeTheNotes checks it.")]
    [AiDotNet.Attributes.PaperDefault(22050, Source = "Spotify's constants.py and inference defaults (spotify/basic-pitch).")]
    public int SampleRate { get; set; } = 22050;

    /// <summary>
    /// Gets or sets the number of frequency bins of the contour output: three per note at the published sizes.
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("The contour bins, the notes and the bins per octave fix one another (contour bins = notes * bins per octave / 12), so none can change alone. BasicPitchPaperTests.LinkedSizes_ChangeTogether checks them.")]
    public int NumHarmonicBins { get; set; } = 264;

    /// <summary>
    /// Gets or sets the number of frequency bins per octave of the constant-Q transform and the contours.
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("The contour bins, the notes and the bins per octave fix one another (contour bins = notes * bins per octave / 12), so none can change alone. BasicPitchPaperTests.LinkedSizes_ChangeTogether checks them.")]
    [AiDotNet.Attributes.PaperDefault(36, Source = "Spotify's constants.py and inference defaults (spotify/basic-pitch).")]
    public int BinsPerOctave { get; set; } = 36;

    /// <summary>
    /// Gets or sets the hop length for the constant-Q transform in samples.
    /// </summary>
    /// <remarks>The transform halves the audio's rate once per octave below the top one, eight times at the published sizes, so this must be a multiple of 256.</remarks>
    [AiDotNet.Attributes.OptionBehaviourExempt("The constant-Q transform of audio reads it; Predict and Train take that transform as their input. BasicPitchPaperTests.AudioAndNoteOptions_ChangeTheNotes checks it.")]
    [AiDotNet.Attributes.PaperDefault(256, Source = "Spotify's constants.py and inference defaults (spotify/basic-pitch).")]
    public int HopLength { get; set; } = 256;

    /// <summary>
    /// Gets or sets the number of harmonics to stack: 0.5, 1, 2, ... times each pitch.
    /// </summary>
    [AiDotNet.Attributes.PaperDefault(8, Source = "Spotify's constants.py and inference defaults (spotify/basic-pitch).")]
    public int NumHarmonics { get; set; } = 8;

    #endregion

    #region Model Architecture

    /// <summary>
    /// Gets or sets the number of MIDI notes to predict (88 piano keys by default, A0 to C8).
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("The contour bins, the notes and the bins per octave fix one another (contour bins = notes * bins per octave / 12), so none can change alone. BasicPitchPaperTests.LinkedSizes_ChangeTogether checks them.")]
    public int NumMidiNotes { get; set; } = 88;

    /// <summary>
    /// Gets or sets the lowest MIDI note (A0 = 21).
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Turning activations into notes reads it; Predict and Train stop at the activations. BasicPitchPaperTests.AudioAndNoteOptions_ChangeTheNotes checks it.")]
    public int MidiOffset { get; set; } = 21;

    /// <summary>
    /// Gets or sets the number of filters of the note and onset convolutions. The contour convolution has a quarter as many.
    /// </summary>
    public int EncoderFilters { get; set; } = 32;

    /// <summary>
    /// Gets or sets the number of 3x39 convolutions before the contour output (1 in the published model).
    /// </summary>
    public int NumEncoderLayers { get; set; } = 1;

    #endregion

    #region Inference

    /// <summary>
    /// Gets or sets the height an onset peak needs to start a note.
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Turning activations into notes reads it; Predict and Train stop at the activations. BasicPitchPaperTests.AudioAndNoteOptions_ChangeTheNotes checks it.")]
    [AiDotNet.Attributes.PaperDefault(0.5, Source = "Spotify's constants.py and inference defaults (spotify/basic-pitch).")]
    public double OnsetThreshold { get; set; } = 0.5;

    /// <summary>
    /// Gets or sets the activation that keeps a note sounding (0.3 in the published decoder).
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Turning activations into notes reads it; Predict and Train stop at the activations. BasicPitchPaperTests.AudioAndNoteOptions_ChangeTheNotes checks it.")]
    [AiDotNet.Attributes.PaperDefault(0.3, Source = "Spotify's constants.py and inference defaults (spotify/basic-pitch).")]
    public double NoteThreshold { get; set; } = 0.3;

    /// <summary>
    /// Gets or sets the duration in seconds a note must exceed (127.7 ms, or 11 frames, in the published decoder).
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Turning activations into notes reads it; Predict and Train stop at the activations. BasicPitchPaperTests.AudioAndNoteOptions_ChangeTheNotes checks it.")]
    public double MinNoteDurationSec { get; set; } = 0.1277;

    /// <summary>
    /// Gets or sets the minimum frequency in Hz for note detection.
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Turning activations into notes reads it; Predict and Train stop at the activations. BasicPitchPaperTests.AudioAndNoteOptions_ChangeTheNotes checks it.")]
    public double MinFrequencyHz { get; set; } = 27.5;

    /// <summary>
    /// Gets or sets the maximum frequency in Hz for note detection.
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Turning activations into notes reads it; Predict and Train stop at the activations. BasicPitchPaperTests.AudioAndNoteOptions_ChangeTheNotes checks it.")]
    public double MaxFrequencyHz { get; set; } = 4186.01;

    #endregion

    #region Model Loading

    /// <summary>
    /// Gets or sets the path to the ONNX model file.
    /// </summary>
    public string? ModelPath { get; set; }

    /// <summary>
    /// Gets or sets the ONNX runtime options.
    /// </summary>
    public OnnxModelOptions OnnxOptions { get; set; } = new();

    #endregion

    #region Training

    /// <summary>
    /// Gets or sets the learning rate for training.
    /// </summary>
    public double LearningRate { get; set; } = 1e-3;

    /// <summary>
    /// Gets or sets the dropout rate before each output convolution. The published model has none.
    /// </summary>
    public double DropoutRate { get; set; } = 0.0;

    #endregion
}

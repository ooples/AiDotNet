using AiDotNet.Models.Options;
using AiDotNet.Onnx;

namespace AiDotNet.Audio.MusicAnalysis;

/// <summary>
/// Configuration options for the Onsets and Frames piano transcription model.
/// </summary>
/// <remarks>
/// <para>
/// Onsets and Frames (Hawthorne et al., 2018, Google Magenta) jointly predicts onsets and
/// frame-level note activations for automatic piano transcription, with convolutional acoustic models
/// and bidirectional LSTMs. The defaults are the network trained for the paper on the MAPS dataset.
/// </para>
/// <para>
/// <b>For Beginners:</b> Onsets and Frames listens to piano music and writes down which notes
/// are being played and when. It detects two things: "onsets" (when a key is pressed) and
/// "frames" (which keys are held down at each moment). By combining both, it produces accurate
/// note-by-note transcriptions of piano recordings.
/// </para>
/// </remarks>
public class OnsetsAndFramesOptions : ModelOptions
{
    #region Audio Preprocessing

    /// <summary>
    /// Gets or sets the expected audio sample rate in Hz.
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only the spectrogram of a recording reads it; Predict and Train take spectrogram frames. OnsetsAndFramesPaperTests.AudioAndNoteOptions_ChangeTheNotes checks it.")]
    [AiDotNet.Attributes.PaperDefault(16000, Source = "Magenta's onsets_frames_transcription configuration.")]
    public int SampleRate { get; set; } = 16000;

    /// <summary>
    /// Gets or sets the number of mel filterbank channels.
    /// </summary>
    [AiDotNet.Attributes.PaperDefault(229, Source = "Magenta's onsets_frames_transcription configuration.")]
    public int NumMels { get; set; } = 229;

    /// <summary>
    /// Gets or sets the FFT window size in samples.
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only the spectrogram of a recording reads it; Predict and Train take spectrogram frames. OnsetsAndFramesPaperTests.AudioAndNoteOptions_ChangeTheNotes checks it.")]
    public int FftSize { get; set; } = 2048;

    /// <summary>
    /// Gets or sets the hop length between frames in samples.
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only the spectrogram of a recording reads it; Predict and Train take spectrogram frames. OnsetsAndFramesPaperTests.AudioAndNoteOptions_ChangeTheNotes checks it.")]
    [AiDotNet.Attributes.PaperDefault(512, Source = "Magenta's onsets_frames_transcription configuration.")]
    public int HopLength { get; set; } = 512;

    /// <summary>
    /// Gets or sets the minimum frequency for the mel filterbank.
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only the spectrogram of a recording reads it; Predict and Train take spectrogram frames. OnsetsAndFramesPaperTests.AudioAndNoteOptions_ChangeTheNotes checks it.")]
    [AiDotNet.Attributes.PaperDefault(30.0, Source = "Magenta's onsets_frames_transcription configuration.")]
    public double FMin { get; set; } = 30.0;

    /// <summary>
    /// Gets or sets the maximum frequency for the mel filterbank.
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only the spectrogram of a recording reads it; Predict and Train take spectrogram frames. OnsetsAndFramesPaperTests.AudioAndNoteOptions_ChangeTheNotes checks it.")]
    public double FMax { get; set; } = 8000.0;

    #endregion

    #region Model Architecture

    /// <summary>
    /// Gets or sets the number of MIDI notes (88 piano keys: A0=21 to C8=108).
    /// </summary>
    public int NumMidiNotes { get; set; } = 88;

    /// <summary>
    /// Gets or sets the lowest MIDI note (A0 = 21).
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Turning activations into notes reads it; Predict and Train stop at the activations. OnsetsAndFramesPaperTests.AudioAndNoteOptions_ChangeTheNotes checks it.")]
    public int MidiOffset { get; set; } = 21;

    /// <summary>
    /// Gets or sets the units of each acoustic model's dense layer (512 in the paper). Its convolutions have a
    /// sixteenth, a sixteenth and an eighth as many filters: 32, 32 and 64.
    /// </summary>
    public int AcousticModelDim { get; set; } = 512;

    /// <summary>
    /// Gets or sets the units of each bidirectional LSTM, half of them in each direction (128 each way in the paper).
    /// </summary>
    public int LstmHiddenSize { get; set; } = 256;

    /// <summary>
    /// Gets or sets the number of bidirectional LSTMs stacked in each detector (1 in the paper).
    /// </summary>
    public int NumLstmLayers { get; set; } = 1;

    #endregion

    #region Inference

    /// <summary>
    /// Gets or sets the onset detection threshold.
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Turning activations into notes reads it; Predict and Train stop at the activations. OnsetsAndFramesPaperTests.AudioAndNoteOptions_ChangeTheNotes checks it.")]
    public double OnsetThreshold { get; set; } = 0.5;

    /// <summary>
    /// Gets or sets the frame (note held) detection threshold.
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Turning activations into notes reads it; Predict and Train stop at the activations. OnsetsAndFramesPaperTests.AudioAndNoteOptions_ChangeTheNotes checks it.")]
    public double FrameThreshold { get; set; } = 0.5;

    /// <summary>
    /// Gets or sets the minimum note duration in seconds.
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Turning activations into notes reads it; Predict and Train stop at the activations. OnsetsAndFramesPaperTests.AudioAndNoteOptions_ChangeTheNotes checks it.")]
    public double MinNoteDurationSec { get; set; } = 0.0;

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
    [AiDotNet.Attributes.PaperDefault(6e-4, Source = "Magenta's onsets_frames_transcription configuration.")]
    public double LearningRate { get; set; } = 6e-4;

    /// <summary>
    /// Gets or sets the dropout rate after the convolutions. The dense layer drops two thirds of it. Magenta trained the
    /// published network with 0.75 and 0.5.
    /// </summary>
    public double DropoutRate { get; set; } = 0.75;

    #endregion
}

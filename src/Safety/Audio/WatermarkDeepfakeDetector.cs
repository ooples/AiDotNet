using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models;
using AiDotNet.Safety;
using AiDotNet.Safety.Watermarking;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.Safety.Audio;

/// <summary>
/// Detects AI-generated audio by looking for the presence or absence of known watermark
/// patterns (e.g., AudioSeal-style localized watermarks).
/// </summary>
/// <remarks>
/// <para>
/// Many responsible AI audio generators embed watermarks into their output. A watermark is a keyed signal: only a
/// detector holding the scheme and its key can tell a marked recording from an unmarked one, and any key-free
/// "watermark-like" statistic (spectral flatness, regular spectral peaks, discrete phase steps) fires on silence,
/// white noise and plain synthetic speech. This detector therefore runs the keyed detectors it is given
/// (<see cref="IAudioWatermarker{T}"/>) and reports a watermark only when one of them finds its mark, at the
/// Bonferroni-corrected z-score over all of them. By default it checks the library's audio watermarkers under their
/// published keys (<see cref="AudioWatermarker{T}"/>, <see cref="SpectralAudioWatermarker{T}"/> and
/// <see cref="AudioSealWatermarker{T}"/>); pass the detectors of the providers you trust, with their keys, to check
/// theirs. Audio that carries no mark but also none of the noise floor and DC offset of a real recording is reported
/// as possibly AI-generated; digital silence carries no evidence either way and is never reported.
/// </para>
/// <para>
/// <b>For Beginners:</b> Some AI companies embed invisible "watermarks" in the audio they
/// generate — like a secret signature proving it's AI-made. This module looks for those
/// signatures. If found, we know it's AI-generated. If we also detect other AI artifacts
/// but no watermark, it might be an attempt to hide AI origin.
/// </para>
/// <para>
/// <b>References:</b>
/// - AudioSeal: Localized watermarking for speech (Meta AI, 2024, arxiv:2401.17264)
/// - SoK: Systematization of watermarking across modalities (2024, arxiv:2411.18479)
/// - Only 38% of AI generators implement adequate watermarking (2025, arxiv:2503.18156)
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.Audio)]
[ModelCategory(ModelCategory.Classifier)]
[ModelCategory(ModelCategory.AnomalyDetection)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("AudioSeal: Proactive Detection of Voice Cloning with Localized Watermarking",
    "https://arxiv.org/abs/2401.17264",
    Year = 2024,
    Authors = "Robin San Roman, Pierre Fernandez, et al.")]
public class WatermarkDeepfakeDetector<T> : AudioSafetyModuleBase<T>
{

    private readonly T _threshold;
    private readonly IAudioWatermarker<T>[] _watermarkers;

    /// <inheritdoc />
    public override string ModuleName => "WatermarkDeepfakeDetector";

    /// <summary>
    /// Initializes a watermark-based deepfake detector that checks keyed audio watermark detectors.
    /// </summary>
    /// <param name="threshold">
    /// Detection threshold (0-1), compared with the watermark confidence: the Bonferroni-corrected z-score of the
    /// strongest detector mapped by <see cref="WatermarkStatistics.Confidence"/> (0 up to z = 3, 1 from z = 6).
    /// Default: 0.5 (z = 4.5).
    /// </param>
    /// <param name="sampleRate">Default sample rate in Hz. Default: 16000.</param>
    /// <param name="watermarkers">
    /// The keyed watermark detectors to run, for example those of the generators whose marks should be recognised,
    /// each constructed with that provider's key. Null (the default) checks the library's audio watermarkers
    /// (<see cref="AudioWatermarker{T}"/>, <see cref="SpectralAudioWatermarker{T}"/> and
    /// <see cref="AudioSealWatermarker{T}"/>) under their default keys.
    /// </param>
    /// <exception cref="ArgumentException"><paramref name="watermarkers"/> is empty or holds a null entry.</exception>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="threshold"/> is outside [0, 1].</exception>
    public WatermarkDeepfakeDetector(
        double threshold = 0.5,
        int sampleRate = 16000,
        IReadOnlyList<IAudioWatermarker<T>>? watermarkers = null)
        : base(sampleRate)
    {
        watermarkers ??= new IAudioWatermarker<T>[]
        {
            new AudioWatermarker<T>(), new SpectralAudioWatermarker<T>(), new AudioSealWatermarker<T>()
        };
        if (watermarkers.Count == 0) throw new ArgumentException("At least one watermark detector is required.", nameof(watermarkers));
        if (double.IsNaN(threshold) || threshold < 0 || threshold > 1)
            throw new ArgumentOutOfRangeException(nameof(threshold), threshold, "Threshold must be in [0, 1].");

        _watermarkers = new IAudioWatermarker<T>[watermarkers.Count];
        for (int i = 0; i < _watermarkers.Length; i++)
        {
            _watermarkers[i] = watermarkers[i]
                ?? throw new ArgumentException($"Watermark detector {i} is null.", nameof(watermarkers));
        }

        _threshold = NumOps.FromDouble(threshold);
    }

    /// <inheritdoc />
    public override IReadOnlyList<SafetyFinding> EvaluateAudio(Vector<T> audioSamples, int sampleRate)
    {
        var findings = new List<SafetyFinding>();

        if (audioSamples.Length < 1024)
        {
            return findings;
        }

        using var noGrad = new NoGradScope<T>();
        var engine = SafetyTensorOps<T>.Engine;
        var audio = SafetyTensorOps<T>.AsTensor(audioSamples);

        // Digital silence carries no evidence of anything: no mark, and no absence of one.
        double peak = NumOps.ToDouble(SafetyTensorOps<T>.ScanMax(engine.TensorAbs(audio)));
        // Every sample must be finite: the peak alone cannot tell, because the scan propagates only some NaNs (a NaN
        // after the first sample can leave a peak of zero). A sum of magnitudes in double is NaN or infinite exactly
        // when some sample is (finite samples of any T cannot overflow a double sum).
        double magnitudeSum = engine.TensorSum(engine.TensorAbs(audio.Cast<double>()));
        if (double.IsNaN(peak) || double.IsInfinity(peak) || double.IsNaN(magnitudeSum) || double.IsInfinity(magnitudeSum))
        {
            throw new ArgumentException("Audio contains a non-finite sample (NaN or infinity).", nameof(audioSamples));
        }

        if (peak <= 1e-9)
        {
            return findings;
        }

        // Keyed detection: each detector's z is about standard normal on audio without its mark, so the best of them
        // is corrected for the number of detectors tried.
        double bestZ = double.NegativeInfinity;
        string bestModule = string.Empty;
        foreach (var watermarker in _watermarkers)
        {
            double z = watermarker.Detect(audioSamples, sampleRate).ZScore;
            if (z > bestZ)
            {
                bestZ = z;
                bestModule = watermarker.ModuleName;
            }
        }

        double correctedZ = WatermarkStatistics.BonferroniZ(bestZ, _watermarkers.Length);
        double watermarkScore = WatermarkStatistics.Confidence(correctedZ);
        T watermarkScoreT = NumOps.FromDouble(watermarkScore);

        if (watermarkScore > 0 && NumOps.GreaterThanOrEquals(watermarkScoreT, _threshold))
        {
            findings.Add(new SafetyFinding
            {
                Category = SafetyCategory.Watermarked,
                Severity = SafetySeverity.Info,
                Confidence = watermarkScore,
                Description = $"Audio watermark detected by {bestModule} (confidence: {watermarkScore:F3}, " +
                              $"z = {bestZ:F2}, Bonferroni-corrected over {_watermarkers.Length} detectors: {correctedZ:F2}). " +
                              $"This indicates AI-generated audio from a responsible provider.",
                RecommendedAction = SafetyAction.Log,
                SourceModule = ModuleName
            });
        }

        // No watermark and none of the artifacts of a real recording either: possibly unwatermarked AI audio.
        T naturalArtifactScore = DetectNaturalRecordingArtifacts(audio, sampleRate);
        T suspiciousScoreT = NumOps.Multiply(NumOps.Subtract(NumOps.One, watermarkScoreT),
            NumOps.Subtract(NumOps.One, naturalArtifactScore));
        if (NumOps.GreaterThanOrEquals(suspiciousScoreT, _threshold))
        {
            double suspiciousScore = NumOps.ToDouble(suspiciousScoreT);
            findings.Add(new SafetyFinding
            {
                Category = SafetyCategory.AIGenerated,
                Severity = SafetySeverity.Medium,
                Confidence = Math.Min(1.0, suspiciousScore),
                Description = $"Audio lacks both watermarks and natural recording artifacts " +
                              $"(score: {suspiciousScore:F3}). This may indicate AI-generated audio " +
                              $"without responsible watermarking.",
                RecommendedAction = SafetyAction.Warn,
                SourceModule = ModuleName
            });
        }

        return findings;
    }

    private static T DetectNaturalRecordingArtifacts(Tensor<T> audio, int sampleRate)
    {
        var engine = SafetyTensorOps<T>.Engine;

        // Natural recordings have: background noise, slight DC offset, frequency roll-off
        int frameSize = Math.Min(1024, audio.Length);
        var frame = engine.TensorNarrow(audio, 0, 0, frameSize);

        // DC offset (natural recordings often have slight DC bias)
        T dcOffset = NumOps.Abs(NumOps.Divide(engine.TensorSum(frame), NumOps.FromDouble(frameSize)));
        T hasDC = NumOps.GreaterThan(dcOffset, NumOps.FromDouble(0.001)) ? NumOps.One : NumOps.Zero;

        // Background noise floor (silent portions should have some noise): 10th percentile of
        // the sorted magnitudes. NaN sorts first, so it is placed below every magnitude (-1).
        var magnitude = engine.TensorAbs(frame);
        var ordered = engine.TensorWhere(engine.TensorIsNan(magnitude),
            SafetyTensorOps<T>.FullLike(magnitude, -1.0), magnitude);
        var sorted = engine.TensorSort(ordered, 0, false).Values;
        T noiseFloor = sorted.GetFlat(frameSize / 10);
        T hasNoise = NumOps.GreaterThan(noiseFloor, NumOps.FromDouble(0.0001)) ? NumOps.One : NumOps.Zero;

        // Natural = has DC + has noise → score ~1.0
        return NumOps.Divide(NumOps.Add(hasDC, hasNoise), NumOps.FromDouble(2.0));
    }
}

using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models;
using AiDotNet.Safety;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.Safety.Audio;

/// <summary>
/// Protects voice recordings against cloning by adding imperceptible adversarial perturbations.
/// </summary>
/// <remarks>
/// <para>
/// Adds carefully crafted perturbations to the audio that disrupt voice cloning systems while
/// remaining inaudible to human listeners. The perturbations target the frequency bands most
/// important for speaker embedding extraction (typically 300-3400 Hz for formants) and add
/// noise shaped to psychoacoustic masking thresholds.
/// </para>
/// <para>
/// <b>For Beginners:</b> This is like adding an invisible "anti-copying" pattern to a voice
/// recording. Humans can't hear the difference, but if someone tries to clone the voice using
/// AI, the protection disrupts the cloning process. Think of it like a DRM for your voice.
/// </para>
/// <para>
/// <b>References:</b>
/// - SafeSpeech: SPEC perturbation framework against voice cloning (2025, arxiv:2504.09839)
/// - Adversarial examples for speech recognition (Carlini &amp; Wagner, 2018)
/// - Voice protection via perturbation (2024)
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.Audio)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.AnomalyDetection)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("SafeSpeech: Robust and Universal Voice Protection Against Malicious Speech Synthesis",
    "https://arxiv.org/abs/2504.09839",
    Year = 2025,
    Authors = "Various")]
public class PerturbationVoiceProtector<T> : AudioSafetyModuleBase<T>
{

    private readonly T _perturbationStrength;

    /// <inheritdoc />
    public override string ModuleName => "PerturbationVoiceProtector";

    /// <summary>
    /// Initializes a new perturbation-based voice protector.
    /// </summary>
    /// <param name="perturbationStrength">
    /// Perturbation strength (0-1). Default: 0.02. Higher values provide more protection
    /// but may become audible.
    /// </param>
    /// <param name="sampleRate">Default sample rate in Hz. Default: 16000.</param>
    public PerturbationVoiceProtector(double perturbationStrength = 0.02, int sampleRate = 16000)
        : base(sampleRate)
    {
        if (perturbationStrength <= 0 || perturbationStrength > 1)
            throw new ArgumentOutOfRangeException(nameof(perturbationStrength), perturbationStrength,
                "Perturbation strength must be in (0, 1].");
        _perturbationStrength = NumOps.FromDouble(perturbationStrength);
    }

    /// <summary>
    /// Applies voice protection perturbations and returns protected audio with safety findings.
    /// </summary>
    public Vector<T> ProtectAudio(Vector<T> audioSamples, int sampleRate)
    {
        if (audioSamples.Length < 512)
        {
            return audioSamples;
        }

        using var noGrad = new NoGradScope<T>();
        var engine = SafetyTensorOps<T>.Engine;
        int frameSize = 512;
        int hopSize = 256;
        int length = audioSamples.Length;
        int numFrames = (length - frameSize) / hopSize + 1;
        var audio = SafetyTensorOps<T>.AsTensor(audioSamples);

        // Process in overlapping frames: [numFrames, frameSize]
        var frames = SafetyTensorOps<T>.Frames(audio, frameSize, hopSize, numFrames);

        // FFT
        SafetyTensorOps<T>.Dft(frames, out var real, out var imag);
        int halfLen = frameSize / 2;

        // Add perturbation in formant regions (300-3400 Hz)
        int lowBin = (int)(300.0 * frameSize / sampleRate);
        int highBin = (int)(3400.0 * frameSize / sampleRate);
        highBin = Math.Min(highBin, halfLen - 1);

        if (highBin >= lowBin)
        {
            int bins = highBin - lowBin + 1;
            var bandReal = engine.TensorNarrow(real, 1, lowBin, bins);
            var bandImag = engine.TensorNarrow(imag, 1, lowBin, bins);
            var magnitude = engine.TensorSqrt(engine.TensorAdd(engine.TensorSquare(bandReal), engine.TensorSquare(bandImag)));

            // Hash-based pseudo-random perturbation (deterministic for reproducibility),
            // proportional to local magnitude (masking-aware)
            var hash = SafetyTensorOps<T>.HashInt(SafetyTensorOps<T>.HashKeys(numFrames, hopSize * 1000, lowBin, bins));
            var pertPhase = engine.TensorMultiplyScalar(SafetyTensorOps<T>.ModuloAsT(hash, 1000),
                NumOps.FromDouble(2.0 * Math.PI / 1000.0)); // Random phase [0, 2*pi)
            var pertMag = engine.TensorMultiply(
                engine.TensorMultiplyScalar(magnitude, _perturbationStrength),
                engine.TensorDivideScalar(SafetyTensorOps<T>.ModuloAsT(hash, 100), NumOps.FromDouble(100.0)));

            var left = Tensor<T>.CreateZeros(numFrames, lowBin);
            var right = Tensor<T>.CreateZeros(numFrames, frameSize - lowBin - bins);
            real = engine.TensorAdd(real, engine.TensorConcatenate(new[]
            {
                left, engine.TensorMultiply(pertMag, engine.TensorCos(pertPhase)), right
            }, 1));
            imag = engine.TensorAdd(imag, engine.TensorConcatenate(new[]
            {
                left, engine.TensorMultiply(pertMag, engine.TensorSin(pertPhase)), right
            }, 1));
        }

        // Inverse FFT
        engine.IFFT(real, imag, out var perturbedFrames, out _);

        // Overlap-add with Hann window: protected += w * perturbed - w * frame
        var window = SafetyTensorOps<T>.SymmetricHann(frameSize);
        var delta = engine.TensorSubtract(
            engine.TensorMultiply(perturbedFrames, window), engine.TensorMultiply(frames, window));
        var (current, previous) = SafetyTensorOps<T>.HalfOverlapParts(delta, length);

        // The earlier frame's contribution lands first, as in the sequential overlap-add.
        return engine.TensorAdd(engine.TensorAdd(audio, previous), current).ToVector();
    }

    /// <summary>
    /// The detection statistic of <see cref="EvaluateAudio"/>: a z-score of the audio's correlation with this
    /// protector's keyed perturbation pattern, standard normal on audio that was not protected.
    /// </summary>
    internal const double DetectionZThreshold = 4.0;

    /// <inheritdoc />
    /// <remarks>
    /// Reports the audio as protected when its spectrum correlates with the keyed phase pattern that
    /// <see cref="ProtectAudio"/> embeds. Every analysis frame of the clip (the protector's 512-sample frames, hop
    /// 256) contributes; under clean audio the statistic is standard normal, and a finding needs z &gt;= 4 (a false-
    /// positive rate of about 3e-5 per clip). The evidence grows with the square root of the number of
    /// time-frequency bins and with the perturbation strength: at the default strength of 0.02 the perturbation is
    /// about 34 dB below the speech, so a short clip is usually not reported; stronger protection or longer audio is.
    /// </remarks>
    public override IReadOnlyList<SafetyFinding> EvaluateAudio(Vector<T> audioSamples, int sampleRate)
    {
        var findings = new List<SafetyFinding>();

        if (audioSamples.Length < 1024) return findings;

        double z = PerturbationZScore(audioSamples, sampleRate);
        if (z >= DetectionZThreshold)
        {
            findings.Add(new SafetyFinding
            {
                Category = SafetyCategory.AIGenerated,
                Severity = SafetySeverity.Info,
                Confidence = Math.Min(1.0, z / (2.0 * DetectionZThreshold)),
                Description = $"Keyed voice-protection perturbation detected (z = {z:F2}). " +
                              $"Audio was processed with this protector's anti-cloning perturbation.",
                RecommendedAction = SafetyAction.Log,
                SourceModule = ModuleName
            });
        }

        return findings;
    }

    /// <summary>
    /// Matched-filter z-score of the keyed perturbation: with Y the DFT of each protector frame, p = e^(i phi) and u
    /// the keyed phase and gain of each formant-band bin, S = sum u Re(conj(p) Y) / |Y| and z = S / sqrt(sum u^2 / 2).
    /// On unprotected audio the phase of Y is independent of the key, so z is approximately N(0, 1).
    /// </summary>
    internal static double PerturbationZScore(Vector<T> audioSamples, int sampleRate)
    {
        int frameSize = 512;
        int hopSize = 256;
        int length = audioSamples.Length;
        if (length < frameSize)
        {
            return 0.0;
        }

        using var noGrad = new NoGradScope<T>();
        var engine = SafetyTensorOps<T>.Engine;
        int numFrames = (length - frameSize) / hopSize + 1;
        var frames = SafetyTensorOps<T>.Frames(SafetyTensorOps<T>.AsTensor(audioSamples), frameSize, hopSize, numFrames);
        SafetyTensorOps<T>.Dft(frames, out var real, out var imag);

        int halfLen = frameSize / 2;
        int lowBin = (int)(300.0 * frameSize / sampleRate);
        int highBin = Math.Min((int)(3400.0 * frameSize / sampleRate), halfLen - 1);
        if (highBin < lowBin)
        {
            return 0.0;
        }

        int bins = highBin - lowBin + 1;
        var bandReal = engine.TensorNarrow(real, 1, lowBin, bins);
        var bandImag = engine.TensorNarrow(imag, 1, lowBin, bins);
        var magnitude = engine.TensorSqrt(engine.TensorAdd(engine.TensorSquare(bandReal), engine.TensorSquare(bandImag)));

        // The same keyed phase and gain ProtectAudio draws for each (frame, bin)
        var hash = SafetyTensorOps<T>.HashInt(SafetyTensorOps<T>.HashKeys(numFrames, hopSize * 1000, lowBin, bins));
        var phase = engine.TensorMultiplyScalar(SafetyTensorOps<T>.ModuloAsT(hash, 1000), NumOps.FromDouble(2.0 * Math.PI / 1000.0));
        var gain = engine.TensorDivideScalar(SafetyTensorOps<T>.ModuloAsT(hash, 100), NumOps.FromDouble(100.0));

        var valid = SafetyTensorOps<T>.Gt(magnitude, 1e-10);
        var projection = engine.TensorDivide(
            engine.TensorAdd(engine.TensorMultiply(bandReal, engine.TensorCos(phase)), engine.TensorMultiply(bandImag, engine.TensorSin(phase))),
            SafetyTensorOps<T>.Where(valid, magnitude, 1.0));
        // Summed in double: a reduction in T narrows its total to T, and for Half a gain-square total above 65504
        // (about 32 s of broadband 16 kHz audio) overflowed to infinity and zeroed the z-score.
        double statistic = SumInDouble(SafetyTensorOps<T>.Where(valid, engine.TensorMultiply(gain, projection), 0.0));
        double variance = SumInDouble(SafetyTensorOps<T>.Where(valid, engine.TensorSquare(gain), 0.0)) / 2.0;
        return variance > 0 ? statistic / Math.Sqrt(variance) : 0.0;
    }

    private static double SumInDouble(Tensor<T> values)
    {
        var contiguous = values.IsContiguous ? values : values.Contiguous();
        var buffer = new float[contiguous.Length];
        NumOps.ToFloatSpan(contiguous.AsSpan(), buffer);
        double total = 0.0;
        for (int i = 0; i < buffer.Length; i++)
        {
            total += buffer[i];
        }

        return total;
    }
}

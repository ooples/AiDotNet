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
/// Protects voice recordings by embedding imperceptible watermarks that survive voice cloning
/// and can be detected in cloned output.
/// </summary>
/// <remarks>
/// <para>
/// Embeds a spread-spectrum watermark into the audio's mid-frequency band that is robust to
/// typical voice processing (resampling, compression, noise addition) and voice cloning.
/// The watermark can later be detected using <see cref="WatermarkDeepfakeDetector{T}"/>.
/// Uses frequency-domain embedding with psychoacoustic masking to ensure inaudibility.
/// </para>
/// <para>
/// <b>For Beginners:</b> This embeds a secret "tag" in the audio that follows the voice
/// even if someone tries to clone it. If cloned audio shows up later, the tag proves where
/// the original voice came from.
/// </para>
/// <para>
/// <b>References:</b>
/// - AudioSeal: Localized watermarking for speech (Meta AI, 2024, arxiv:2401.17264)
/// - SoK: Systematization of watermarking across modalities (2024, arxiv:2411.18479)
/// - Watermarking survey: unified framework (2025, arxiv:2504.03765)
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.Audio)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.AnomalyDetection)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("AudioSeal: Proactive Detection of Voice Cloning with Localized Watermarking",
    "https://arxiv.org/abs/2401.17264",
    Year = 2024,
    Authors = "Robin San Roman, Pierre Fernandez, et al.")]
public class WatermarkVoiceProtector<T> : AudioSafetyModuleBase<T>
{

    private readonly T _watermarkStrength;
    private readonly int _watermarkKey;

    /// <inheritdoc />
    public override string ModuleName => "WatermarkVoiceProtector";

    /// <summary>
    /// Initializes a new watermark-based voice protector.
    /// </summary>
    /// <param name="watermarkStrength">
    /// Watermark strength (0-1): each marked bin moves by this fraction of its own magnitude. Default: 0.1, which
    /// marks the 1-6 kHz band about 20 dB below the audio and reaches a detection z of 6 to 10 on 3 s of speech-like
    /// audio. The detection z grows as strength x sqrt(frames x bins), so 0.01 needs about 100 times more audio.
    /// </param>
    /// <param name="watermarkKey">
    /// Secret key for watermark generation. Default: 42. Different keys produce different watermarks.
    /// </param>
    /// <param name="sampleRate">Default sample rate in Hz. Default: 16000.</param>
    public WatermarkVoiceProtector(double watermarkStrength = 0.1, int watermarkKey = 42, int sampleRate = 16000)
        : base(sampleRate)
    {
        if (double.IsNaN(watermarkStrength) || double.IsInfinity(watermarkStrength) || watermarkStrength <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(watermarkStrength), watermarkStrength,
                "Watermark strength must be a positive, finite number.");
        }

        _watermarkStrength = NumOps.FromDouble(watermarkStrength);
        _watermarkKey = watermarkKey;
    }

    /// <summary>
    /// Embeds a watermark into the audio and returns the watermarked audio.
    /// </summary>
    public Vector<T> EmbedWatermark(Vector<T> audioSamples, int sampleRate)
        => EmbedWatermark(audioSamples, sampleRate, FrameBatch);

    /// <summary>
    /// The number of frames transformed per tensor batch, so the spectra of a long recording are never held at once.
    /// </summary>
    internal const int FrameBatch = 1024;

    /// <summary>
    /// <see cref="EmbedWatermark(Vector{T}, int)"/> with <paramref name="frameBatch"/> frames transformed at a time.
    /// Batches overlap-add into one output, and the chip sequence is indexed by the global frame, so the result does
    /// not depend on the batch size.
    /// </summary>
    internal Vector<T> EmbedWatermark(Vector<T> audioSamples, int sampleRate, int frameBatch)
    {
        if (frameBatch < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(frameBatch), "At least one frame must be processed per batch.");
        }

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

        var window = SafetyTensorOps<T>.SymmetricHann(frameSize);
        int halfLen = frameSize / 2;

        // Embed spread-spectrum watermark in mid-frequency band (1kHz - 6kHz)
        int lowBin = Math.Max(1, (int)(1000.0 * frameSize / sampleRate));
        int highBin = Math.Min((int)(6000.0 * frameSize / sampleRate), halfLen - 1);

        // Frames are transformed in bounded batches. Batch frames [first, first + count) cover samples
        // [first * hop, (first + count + 1) * hop); only the last hop of them is shared with the next batch, so the
        // rest is final and the shared hop is carried over.
        var resultParts = new List<Tensor<T>>();
        var weightParts = new List<Tensor<T>>();
        Tensor<T>? carry = null;
        Tensor<T>? carryWeight = null;
        for (int first = 0; first < numFrames; first += frameBatch)
        {
            int count = Math.Min(frameBatch, numFrames - first);
            int segmentLength = (count + 1) * hopSize;
            var segment = engine.TensorNarrow(audio, 0, first * hopSize, segmentLength);

            // Hann-windowed frames: [count, frameSize]
            var frames = engine.TensorMultiply(SafetyTensorOps<T>.Frames(segment, frameSize, hopSize, count), window);
            SafetyTensorOps<T>.Dft(frames, out var real, out var imag);
            var perturbationFrames = Tensor<T>.CreateZeros(count, frameSize);

            if (highBin >= lowBin)
            {
                int bins = highBin - lowBin + 1;

                // Pseudo-random watermark chip based on key, bin and global frame index
                var chipValue = ChipValues(_watermarkKey, lowBin, bins, count, first);
                var bandReal = engine.TensorNarrow(real, 1, lowBin, bins);
                var bandImag = engine.TensorNarrow(imag, 1, lowBin, bins);
                var magnitude = engine.TensorSqrt(engine.TensorAdd(engine.TensorSquare(bandReal), engine.TensorSquare(bandImag)));
                var delta = engine.TensorMultiply(engine.TensorMultiplyScalar(magnitude, _watermarkStrength), chipValue);

                // The change goes into bin k and its conjugate N - k: changing bin k alone left the inverse DFT
                // complex, and its real part kept only half of the mark.
                SafetyTensorOps<T>.HermitianBandSpectrum(delta, Tensor<T>.CreateZeros(count, bins), lowBin, frameSize,
                    out var deltaReal, out var deltaImag);
                engine.IFFT(deltaReal, deltaImag, out perturbationFrames, out _);
            }

            // Overlap-add of the windowed perturbation within the batch; the audio itself is not resynthesized.
            var weighted = engine.TensorMultiply(perturbationFrames, window);
            var windowEnergy = engine.TensorBroadcastTo(
                engine.Reshape(engine.TensorSquare(window), new[] { 1, frameSize }), new[] { count, frameSize });
            var (current, previous) = SafetyTensorOps<T>.HalfOverlapParts(weighted, segmentLength);
            var (currentWeight, previousWeight) = SafetyTensorOps<T>.HalfOverlapParts(windowEnergy, segmentLength);
            carry = AppendFinal(resultParts, engine.TensorAdd(previous, current), carry, hopSize);
            carryWeight = AppendFinal(weightParts, engine.TensorAdd(previousWeight, currentWeight), carryWeight, hopSize);
        }

        int coveredLength = (numFrames + 1) * hopSize;
        if (carry is not null && carryWeight is not null)
        {
            resultParts.Add(carry);
            weightParts.Add(carryWeight);
        }

        if (length > coveredLength)
        {
            resultParts.Add(Tensor<T>.CreateZeros(length - coveredLength));
            weightParts.Add(Tensor<T>.CreateZeros(length - coveredLength));
        }

        var result = engine.TensorConcatenate(resultParts.ToArray(), 0);
        var windowSum = engine.TensorConcatenate(weightParts.ToArray(), 0);

        // WOLA synthesis of the mark: divide by the window-energy sum, floored so the partly covered first and last
        // half frames taper the mark instead of dividing it by a vanishing window energy (which multiplied it by up to
        // 1 / w(n) there).
        double floor = SafetyTensorOps<T>.HannHalfOverlapEnergyFloor;
        var floored = SafetyTensorOps<T>.Where(SafetyTensorOps<T>.Lt(windowSum, floor), floor, windowSum);
        return engine.TensorAdd(audio, engine.TensorDivide(result, floored)).ToVector();
    }

    /// <summary>
    /// The detection confidence from which <see cref="EvaluateAudio"/> reports the watermark: 0.3, a z-score of 3.9
    /// (one-sided false-positive rate 4.8e-5).
    /// </summary>
    private const double ReportThreshold = 0.3;

    /// <inheritdoc />
    /// <remarks>
    /// Reports the watermark of this protector's key when the correlation z-score (see
    /// <see cref="WatermarkStatistics"/>) reaches a confidence of 0.3 (z = 3.9). The z-score is about standard normal
    /// for audio without this key's mark, whatever its loudness, and grows with the length of marked audio.
    /// </remarks>
    public override IReadOnlyList<SafetyFinding> EvaluateAudio(Vector<T> audioSamples, int sampleRate)
    {
        var findings = new List<SafetyFinding>();

        if (audioSamples.Length < 512) return findings;

        double z = DetectWatermarkZ(audioSamples, sampleRate);
        double confidence = WatermarkStatistics.Confidence(z);

        if (confidence > 0 && confidence >= ReportThreshold)
        {
            findings.Add(new SafetyFinding
            {
                Category = SafetyCategory.Watermarked,
                Severity = SafetySeverity.Info,
                Confidence = confidence,
                Description = $"Voice watermark detected (confidence: {confidence:F3}, z = {z:F2}, " +
                              $"p = {WatermarkStatistics.UpperTailProbability(z):E1}). Audio contains embedded identification watermark.",
                RecommendedAction = SafetyAction.Log,
                SourceModule = ModuleName
            });
        }

        return findings;
    }

    /// <summary>
    /// The correlation z-score of this key's chip pattern over every frame: z = sum(w c) / sqrt(sum(w^2)), with
    /// w = clip(Re X / rms(Re X over the frame's band), -3, 3) and c the +/-1 chip of each (frame, bin).
    /// </summary>
    /// <remarks>
    /// The weights are normalized per frame, so the statistic does not change with the gain of the audio, and they do
    /// not depend on the key, so for audio without this key's mark (or with another key's) z is approximately standard
    /// normal. The previous statistic correlated the raw real parts of 8 frames and multiplied by 10, so it grew with
    /// loudness and could not separate marked from clean audio. Silent frames carry no evidence and are skipped.
    /// </remarks>
    private double DetectWatermarkZ(Vector<T> audio, int sampleRate)
    {
        const int frameSize = 512;
        const int hopSize = 256;
        int numFrames = (audio.Length - frameSize) / hopSize + 1;
        if (numFrames < 1) return 0.0;

        int halfLen = frameSize / 2;
        int lowBin = Math.Max(1, (int)(1000.0 * frameSize / sampleRate));
        int highBin = Math.Min((int)(6000.0 * frameSize / sampleRate), halfLen - 1);
        if (highBin < lowBin) return 0.0;
        int bins = highBin - lowBin + 1;

        using var noGrad = new NoGradScope<T>();
        var engine = SafetyTensorOps<T>.Engine;
        var signal = SafetyTensorOps<T>.AsTensor(audio);
        var window = SafetyTensorOps<T>.SymmetricHann(frameSize);
        double numerator = 0, energy = 0;
        for (int first = 0; first < numFrames; first += FrameBatch)
        {
            int count = Math.Min(FrameBatch, numFrames - first);
            var segment = engine.TensorNarrow(signal, 0, first * hopSize, (count + 1) * hopSize);
            var frames = engine.TensorMultiply(SafetyTensorOps<T>.Frames(segment, frameSize, hopSize, count), window);
            SafetyTensorOps<T>.Dft(frames, out var real, out _);

            // The band energy, the per-frame scale and the weights run in double: in a narrow T a squared bin overflows
            // (Half past 65504, so a bin above about 256 from a loud clip), which made the frame's RMS infinite, every
            // ratio zero and the frame silently drop out of detection. A batch also sums up to FrameBatch * bins
            // weights, which can exceed a narrow T, so both reductions are double too.
            var band = engine.TensorNarrow(real, 1, lowBin, bins).Contiguous().Cast<double>();
            var grid = new[] { count, bins };
            var rms = engine.TensorSqrt(engine.ReduceMean(engine.TensorSquare(band), new[] { 1 }, true));
            var voiced = SafetyTensorOps<double>.Gt(rms, 1e-12);
            var scale = engine.TensorBroadcastTo(SafetyTensorOps<double>.Where(voiced, rms, 1.0), grid);
            var ratio = engine.TensorDivide(band, scale);
            var clipped = SafetyTensorOps<double>.Where(SafetyTensorOps<double>.Gt(ratio, 3.0), 3.0,
                SafetyTensorOps<double>.Where(SafetyTensorOps<double>.Lt(ratio, -3.0), -3.0, ratio));
            var weights = engine.TensorMultiply(clipped, engine.TensorBroadcastTo(voiced, grid));

            var chips = ChipValues(_watermarkKey, lowBin, bins, count, first);
            numerator += engine.TensorSum(engine.TensorMultiply(weights, chips.Cast<double>()));
            energy += engine.TensorSum(engine.TensorSquare(weights));
        }

        return WatermarkStatistics.CorrelationZ(numerator, energy);
    }

    /// <summary>
    /// Adds the carried overlap to the start of a batch's overlap-added segment, appends every sample no later batch
    /// reaches to <paramref name="parts"/>, and returns the last <paramref name="hop"/> samples as the new carry.
    /// </summary>
    private static Tensor<T> AppendFinal(List<Tensor<T>> parts, Tensor<T> segment, Tensor<T>? carry, int hop)
    {
        var engine = SafetyTensorOps<T>.Engine;
        int length = segment.Shape[0];
        if (carry is not null)
        {
            segment = engine.TensorConcatenate(new[]
            {
                engine.TensorAdd(engine.TensorNarrow(segment, 0, 0, hop), carry),
                engine.TensorNarrow(segment, 0, hop, length - hop)
            }, 0);
        }

        parts.Add(engine.TensorNarrow(segment, 0, 0, length - hop).Contiguous());
        return engine.TensorNarrow(segment, 0, length - hop, hop).Contiguous();
    }

    /// <summary>
    /// The +1/-1 watermark chip of every (frame, bin) pair, <c>[frames, bins]</c> for bins
    /// <c>lowBin .. lowBin + bins - 1</c>: the low bit of the key/bin/frame hash
    /// (<c>key * 2654435761 + bin * 2246822519 + frame * 3266489917</c>, wrapping, then one
    /// finalizer round) maps 1 to +1 and 0 to -1.
    /// </summary>
    private static Tensor<T> ChipValues(int key, int lowBin, int bins, int frames, int firstFrame = 0)
    {
        var engine = SafetyTensorOps<T>.Engine;
        var grid = new[] { frames, bins };
        int keyTerm;
        unchecked
        {
            keyTerm = key * (int)2654435761;
        }

        var binTerm = engine.Reshape(
            engine.TensorMultiplyScalar(engine.TensorArange<int>(lowBin, lowBin + bins, 1), unchecked((int)2246822519)),
            new[] { 1, bins });
        var frameTerm = engine.Reshape(
            engine.TensorMultiplyScalar(engine.TensorArange<int>(firstFrame, firstFrame + frames, 1), unchecked((int)3266489917)),
            new[] { frames, 1 });
        var hash = engine.TensorAddScalar(
            engine.TensorAdd(engine.TensorBroadcastTo(binTerm, grid), engine.TensorBroadcastTo(frameTerm, grid)),
            keyTerm);
        var sixteen = Tensor<int>.CreateDefault(grid, 16);
        hash = engine.TensorMultiplyScalar(
            engine.TensorBitwiseXor(engine.TensorBitwiseRightShift(hash, sixteen), hash), 0x45d9f3b);
        hash = engine.TensorBitwiseXor(engine.TensorBitwiseRightShift(hash, sixteen), hash);
        var chip = engine.TensorTake(SafetyTensorOps<T>.Range(2),
            engine.TensorBitwiseAnd(hash, Tensor<int>.CreateDefault(grid, 1)));
        return SafetyTensorOps<T>.Affine(chip, 2.0, -1.0);
    }
}

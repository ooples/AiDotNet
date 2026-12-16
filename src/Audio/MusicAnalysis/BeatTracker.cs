using AiDotNet.Attributes;
using AiDotNet.Audio.Features;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Audio.MusicAnalysis;

/// <summary>
/// Extracts beat and tempo information from audio.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Beat tracking involves detecting the tempo (beats per minute) and the
/// specific times when beats occur in the audio. This is fundamental for
/// music synchronization and rhythm analysis.
/// </para>
/// <para><b>For Beginners:</b> The "beat" is what you tap your foot to when
/// listening to music. This algorithm finds:
/// - Tempo: How fast the music is (measured in BPM - beats per minute)
/// - Beat times: Exactly when each beat occurs in the song
///
/// For example, a typical pop song is around 120 BPM, meaning there are
/// 120 beats per minute (2 beats per second).
///
/// Usage:
/// <code>
/// var tracker = new BeatTracker&lt;float&gt;();
/// var result = tracker.Track(audioTensor);
/// // Result is available in the returned value
/// foreach (var beat in result.BeatTimes.Take(10))
///     Console.WriteLine($"Beat at {beat:F3}s");
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Audio)]
[ModelCategory(ModelCategory.SignalProcessing)]
[ModelTask(ModelTask.SignalProcessing)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Beat Tracking by Dynamic Programming", "https://doi.org/10.1006/jnca.2006.0150")]
public class BeatTracker<T> : MusicAnalysisBase<T>
{
    private readonly SpectralFeatureExtractor<T> _spectralExtractor;
    private readonly BeatTrackerOptions _options;
    private readonly int _fluxIndex;

    /// <summary>
    /// Gets the minimum BPM for beat detection.
    /// </summary>
    public double MinBPM => _options.MinTempo;

    /// <summary>
    /// Gets the maximum BPM for beat detection.
    /// </summary>
    public double MaxBPM => _options.MaxTempo;

    /// <summary>
    /// Creates a new beat tracker.
    /// </summary>
    /// <param name="options">Beat tracking options.</param>
    public BeatTracker(BeatTrackerOptions? options = null)
    {
        _options = options ?? new BeatTrackerOptions();
        ValidateOptions(_options);

        // Set base class properties
        SampleRate = _options.SampleRate;
        HopLength = _options.HopLength;
        FftSize = _options.FftSize;

        // Create spectral extractor - ensure Flux is included for beat tracking
        // We use Flux (spectral change) as the onset strength signal
        _spectralExtractor = new SpectralFeatureExtractor<T>(new SpectralFeatureOptions
        {
            SampleRate = _options.SampleRate,
            FftSize = _options.FftSize,
            HopLength = _options.HopLength,
            // Ensure Flux is enabled - it's part of Basic by default
            FeatureTypes = SpectralFeatureType.Flux
        });

        // Get the actual index of Flux in the feature tensor
        _fluxIndex = _spectralExtractor.GetFeatureIndex(SpectralFeatureType.Flux);

        if (_fluxIndex < 0)
        {
            throw new InvalidOperationException(
                "BeatTracker requires spectral flux feature but it is not available. " +
                "Ensure SpectralFeatureType.Flux is enabled in the extractor options.");
        }
    }

    /// <summary>
    /// Tracks beats in the audio.
    /// </summary>
    /// <param name="audio">Audio samples as a tensor.</param>
    /// <returns>Beat tracking result with tempo and beat times.</returns>
    public BeatTrackingResult<T> Track(Tensor<T> audio)
    {
        ValidateOptions(_options);
        // Compute spectral flux (onset strength)
        var onsetEnvelope = ComputeOnsetEnvelopeInternal(audio);

        // Estimate tempo from onset autocorrelation
        double tempo = EstimateTempoFromEnvelope(onsetEnvelope);

        // Track beats using dynamic programming
        var beatTimes = TrackBeats(onsetEnvelope, tempo);

        return new BeatTrackingResult<T>
        {
            Tempo = NumOps.FromDouble(tempo),
            TempoConfidence = ComputeConfidence(onsetEnvelope, beatTimes),
            BeatTimes = beatTimes,
            BeatInterval = tempo > 0 ? 60.0 / tempo : 0.0
        };
    }

    /// <summary>
    /// Tracks beats in the audio.
    /// </summary>
    /// <param name="audio">Audio samples as a vector.</param>
    /// <returns>Beat tracking result.</returns>
    public BeatTrackingResult<T> Track(Vector<T> audio)
    {
        var tensor = new Tensor<T>([audio.Length], audio);
        return Track(tensor);
    }

    private Tensor<T> ComputeOnsetEnvelopeInternal(Tensor<T> audio)
    {
        // Use spectral flux as onset strength
        var features = _spectralExtractor.Extract(audio);

        // Features shape: [numFrames, numFeatures]
        int numFrames = features.Shape[0];
        if (numFrames == 0)
            return new Tensor<T>([0]);

        // Spectral flux (dynamically determined column), half-wave rectified to only keep increases:
        // max(0, flux), NaN propagating as Math.Max does
        var zeros = new Tensor<T>([numFrames]);
        var flux = Engine.Reshape(Engine.TensorSlice(features, [0, _fluxIndex], [numFrames, 1]), [numFrames]);
        var onsetEnvelope = Engine.TensorWhere(Engine.TensorLessThan(flux, NumOps.Zero), zeros, flux);

        // Smoothing: mean over the frames i - w .. i + w that exist
        int smoothWindow = _options.SmoothingWindow;
        var sum = zeros;
        var count = new int[numFrames];
        for (int i = 0; i < numFrames; i++)
            count[i] = Math.Max(0, Math.Min(numFrames - 1, i + smoothWindow) - Math.Max(0, i - smoothWindow) + 1);
        for (int k = -smoothWindow; k <= smoothWindow; k++)
        {
            if (Math.Abs(k) >= numFrames) continue;
            var shifted = k >= 0
                ? Engine.Concat(new[] { Engine.TensorSlice(onsetEnvelope, [k], [numFrames - k]), new Tensor<T>([k]) }, 0)
                : Engine.Concat(new[] { new Tensor<T>([-k]), Engine.TensorSlice(onsetEnvelope, [0], [numFrames + k]) }, 0);
            sum = Engine.TensorAdd(sum, shifted);
        }
        return Engine.TensorDivide(sum, new Tensor<int>(count, [numFrames]).Cast<T>());
    }

    /// <summary>
    /// Rejects option values that leave no valid lag range: the frame rate and tempo bounds must be
    /// positive, the maximum tempo at least the minimum, and the lag at the minimum tempo must fit in
    /// an <see cref="int"/>.
    /// </summary>
    private static void ValidateOptions(BeatTrackerOptions options)
    {
        if (options.SampleRate <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), options.SampleRate, "BeatTrackerOptions.SampleRate must be positive.");
        if (options.HopLength <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), options.HopLength, "BeatTrackerOptions.HopLength must be positive.");
        if (!(options.MinTempo > 0))
            throw new ArgumentOutOfRangeException(nameof(options), options.MinTempo, "BeatTrackerOptions.MinTempo must be positive.");
        if (!(options.MaxTempo >= options.MinTempo))
            throw new ArgumentOutOfRangeException(nameof(options), options.MaxTempo, "BeatTrackerOptions.MaxTempo must be at least MinTempo.");
        double maxLag = options.SampleRate / (double)options.HopLength * 60.0 / options.MinTempo;
        if (maxLag > int.MaxValue)
            throw new ArgumentOutOfRangeException(nameof(options), options.MinTempo, "BeatTrackerOptions.MinTempo is too small: the beat lag in frames does not fit in an int.");
    }

    private double EstimateTempoFromEnvelope(Tensor<T> onsetEnvelope)
    {
        // Compute autocorrelation of onset envelope
        int maxLag = (int)(_options.SampleRate / (double)_options.HopLength * 60.0 / _options.MinTempo);
        int minLag = (int)(_options.SampleRate / (double)_options.HopLength * 60.0 / _options.MaxTempo);

        // The best lag is the first whose correlation beats 0 and every earlier lag (NaN never wins)
        int bestLag = minLag;
        int length = onsetEnvelope.Length;
        int lagEnd = Math.Min(maxLag, length);
        if (lagEnd > minLag)
        {
            var correlations = new T[lagEnd - minLag];
            for (int lag = minLag; lag < lagEnd; lag++)
            {
                int overlap = length - lag;
                correlations[lag - minLag] = Engine.TensorSum(Engine.TensorMultiply(
                    Engine.TensorSlice(onsetEnvelope, [0], [overlap]), Engine.TensorSlice(onsetEnvelope, [lag], [overlap])));
            }

            var candidates = Engine.Concat(new[] { new Tensor<T>([1]), new Tensor<T>(correlations, [correlations.Length]) }, 0);
            int best = AudioEngineOps.FirstArgMaxSequential(Engine, candidates);
            if (best > 0)
                bestLag = minLag + best - 1;
        }

        // Convert lag to tempo (BPM)
        double frameRate = _options.SampleRate / (double)_options.HopLength;
        double beatPeriod = bestLag / frameRate; // seconds
        double tempo = 60.0 / beatPeriod;

        // Clamp to valid range
        return Math.Max(_options.MinTempo, Math.Min(tempo, _options.MaxTempo));
    }

    /// <summary>
    /// Ellis's (2007) dynamic-programming beat tracker as librosa's <c>beat_track</c> runs it: the onset envelope,
    /// normalized by its standard deviation and smoothed by a Gaussian of the beat period, is the local score; a beat at
    /// frame t chains to the best earlier beat in <c>[t - 2p, t - p/2]</c>, scored as its cumulative score plus the
    /// log-domain tempo penalty <c>-tightness * log(d / p)^2</c>; the chain is read back from the last strong local
    /// maximum of the cumulative score, and weak leading and trailing beats are trimmed.
    /// </summary>
    /// <remarks>
    /// Restricting predecessors to <c>[t - 2p, t - p/2]</c> is what keeps consecutive beats at least half a period apart.
    /// The tightness is <c>0.5 / TempoFlexibility^2</c>, so <c>-tightness * log(d / p)^2</c> is, to first order in
    /// <c>(d - p) / p</c>, the log of the Gaussian with relative standard deviation
    /// <see cref="BeatTrackerOptions.TempoFlexibility"/>.
    /// </remarks>
    private List<double> TrackBeats(Tensor<T> onsetEnvelope, double tempo)
    {
        var beatTimes = new List<double>();
        double frameRate = _options.SampleRate / (double)_options.HopLength;
        double[] envelope = onsetEnvelope.Cast<double>().Data.Span.ToArray();
        int numFrames = envelope.Length;
        if (numFrames == 0 || !envelope.Any(value => value != 0.0) || !(tempo > 0))
            return beatTimes;

        // numpy's round (half to even), as Math.Round.
        int period = Math.Max(1, (int)Math.Round(60.0 * frameRate / tempo));
        var localScore = BeatLocalScore(envelope, period);

        int windowStart = -2 * period;
        int windowEnd = -(int)Math.Round(period / 2.0);
        int windowLength = Math.Max(0, windowEnd - windowStart + 1);
        // -tightness * log(d/p)^2 with tightness = 0.5 / flexibility^2, computed as -0.5 * (log(d/p) / flexibility)^2 so a
        // tiny flexibility cannot overflow the reciprocal. Zero flexibility is the limit: only the exact period is allowed.
        double flexibility = _options.TempoFlexibility;
        var transitionWeight = new double[windowLength];
        for (int k = 0; k < windowLength; k++)
        {
            double ratio = Math.Log(-(windowStart + k) / (double)period);
            if (flexibility > 0)
            {
                double standardized = ratio / flexibility;
                transitionWeight[k] = -0.5 * standardized * standardized;
            }
            else
            {
                transitionWeight[k] = ratio == 0.0 ? 0.0 : double.NegativeInfinity;
            }
        }

        double maxLocalScore = double.NegativeInfinity;
        foreach (double value in localScore) maxLocalScore = Math.Max(maxLocalScore, value);

        var cumulative = new double[numFrames];
        var backlink = new int[numFrames];
        bool firstBeat = true;
        for (int t = 0; t < numFrames; t++)
        {
            // Predecessors before the first frame contribute only the transition weight (librosa's zero padding).
            double best = double.NegativeInfinity;
            int bestOffset = windowStart;
            for (int k = 0; k < windowLength; k++)
            {
                int j = t + windowStart + k;
                double candidate = transitionWeight[k] + (j >= 0 ? cumulative[j] : 0.0);
                if (candidate > best)
                {
                    best = candidate;
                    bestOffset = j;
                }
            }

            cumulative[t] = localScore[t] + (windowLength > 0 ? best : 0.0);
            if (windowLength == 0 || (firstBeat && localScore[t] < 0.01 * maxLocalScore))
            {
                backlink[t] = -1;
            }
            else
            {
                backlink[t] = bestOffset;
                firstBeat = false;
            }
        }

        var beats = new List<int>();
        for (int frame = LastBeat(cumulative); frame >= 0; frame = backlink[frame])
            beats.Add(frame);
        beats.Reverse();

        foreach (int beatFrame in TrimBeats(localScore, beats))
            beatTimes.Add(beatFrame / frameRate);
        return beatTimes;
    }

    /// <summary>
    /// The onset envelope divided by its sample standard deviation and convolved ("same") with
    /// <c>exp(-0.5 * (m * 32 / p)^2)</c>, m = -p .. p.
    /// </summary>
    private static double[] BeatLocalScore(double[] envelope, int period)
    {
        int n = envelope.Length;
        double mean = 0;
        foreach (double value in envelope) mean += value;
        mean /= n;
        double squares = 0;
        foreach (double value in envelope) squares += (value - mean) * (value - mean);
        double std = n > 1 ? Math.Sqrt(squares / (n - 1)) : 0.0;
        double scale = std > 0 ? 1.0 / std : 1.0;

        var window = new double[2 * period + 1];
        for (int m = -period; m <= period; m++)
        {
            double x = m * 32.0 / period;
            window[m + period] = Math.Exp(-0.5 * x * x);
        }

        var score = new double[n];
        for (int i = 0; i < n; i++)
        {
            double sum = 0;
            int lo = Math.Max(-period, -i), hi = Math.Min(period, n - 1 - i);
            for (int m = lo; m <= hi; m++) sum += envelope[i + m] * window[m + period];
            score[i] = sum * scale;
        }

        return score;
    }

    /// <summary>
    /// The last local maximum of the cumulative score above half the median of all its local maxima (librosa
    /// <c>__last_beat</c>); the global maximum when there is no local maximum.
    /// </summary>
    private static int LastBeat(double[] cumulative)
    {
        int n = cumulative.Length;
        var isMax = new bool[n];
        var maxima = new List<double>();
        for (int i = 0; i < n; i++)
        {
            double previous = cumulative[Math.Max(0, i - 1)], next = cumulative[Math.Min(n - 1, i + 1)];
            isMax[i] = cumulative[i] > previous && cumulative[i] >= next;
            if (isMax[i]) maxima.Add(cumulative[i]);
        }

        if (maxima.Count > 0)
        {
            maxima.Sort();
            int middle = maxima.Count / 2;
            double median = maxima.Count % 2 == 1 ? maxima[middle] : 0.5 * (maxima[middle - 1] + maxima[middle]);
            for (int i = n - 1; i >= 0; i--)
                if (isMax[i] && cumulative[i] * 2 > median) return i;
        }

        int best = 0;
        for (int i = 1; i < n; i++) if (cumulative[i] > cumulative[best]) best = i;
        return best;
    }

    /// <summary>
    /// Drops weak leading and trailing beats (librosa <c>__trim_beats</c> with trim): the local score at the beats,
    /// smoothed by a 5-point Hann window, must exceed half its root mean square; the beats from the first such beat
    /// through the last such beat are kept.
    /// </summary>
    private static List<int> TrimBeats(double[] localScore, List<int> beats)
    {
        int count = beats.Count;
        if (count == 0) return beats;
        var hann = new[] { 0.0, 0.5, 1.0, 0.5, 0.0 };
        var smooth = new double[count];
        double squares = 0;
        for (int i = 0; i < count; i++)
        {
            double sum = 0;
            for (int m = -2; m <= 2; m++)
            {
                int j = i + m;
                if (j >= 0 && j < count) sum += localScore[beats[j]] * hann[2 - m];
            }

            smooth[i] = sum;
            squares += sum * sum;
        }

        double threshold = 0.5 * Math.Sqrt(squares / count);
        int first = -1, last = -1;
        for (int i = 0; i < count; i++)
        {
            if (smooth[i] > threshold)
            {
                if (first < 0) first = i;
                last = i;
            }
        }

        return first < 0 ? new List<int>() : beats.GetRange(first, last - first + 1);
    }

    /// <summary>
    /// <c>exp(-0.5 * ((d - p) / p)^2 / flexibility^2)</c> for the beat distances
    /// <c>d = maxWindow, maxWindow - 1, ..., 1</c> and expected period <c>p</c> frames.
    /// </summary>
    /// <remarks>
    /// The distances are frame indices, so they are formed exactly (an index arange in a narrow
    /// <typeparamref name="T"/> such as Half stops being exact past 2048) and the Gaussian is evaluated
    /// in double; only the weights in [0, 1] are returned in <typeparamref name="T"/>.
    /// </remarks>
    internal static Tensor<T> TempoPenaltyByDistance(AiDotNet.Tensors.Engines.IEngine engine, int maxWindow, double beatPeriodFrames, double tempoFlexibility)
    {
        if (maxWindow <= 0) return new Tensor<T>([0]);
        var distance = engine.TensorArange<int>(maxWindow, 0, -1).Cast<double>();
        var deviation = engine.TensorDivideScalar(
            engine.TensorAbs(engine.TensorSubtractScalar(distance, beatPeriodFrames)), beatPeriodFrames);
        return engine.TensorExp(engine.TensorMultiplyScalar(
            engine.TensorSquare(deviation), -0.5 / (tempoFlexibility * tempoFlexibility))).Cast<T>();
    }

    private T ComputeConfidence(Tensor<T> onsetEnvelope, List<double> beatTimes)
    {
        if (beatTimes.Count < 2) return NumOps.Zero;

        double frameRate = _options.SampleRate / (double)_options.HopLength;

        // Compute how well beats align with onset peaks: the mean of envelope[beat] / max(envelope)
        // (the maximum skips NaN, as Enumerable.Max does, and is NaN only when every value is)
        int length = onsetEnvelope.Length;
        var isNaN = Engine.TensorIsNan(onsetEnvelope);
        var ranked = Engine.TensorWhere(isNaN, Tensor<T>.CreateDefault([length], AudioEngineOps.NegativeInfinityOrMin<T>()), onsetEnvelope);
        int nanCount = Engine.TensorCountNonzero(isNaN);
        T maxEnvelope = nanCount == length ? NumOps.FromDouble(double.NaN) : Engine.TensorMaxValue(ranked);
        // The 1e-10 floor is compared in double: in Half it rounds to 0, and a silent envelope would
        // then divide 0 by 0 instead of scoring 0.
        if (NumOps.ToDouble(maxEnvelope) < 1e-10) return NumOps.Zero;

        var frames = new List<int>();
        foreach (double beatTime in beatTimes)
        {
            int frame = (int)(beatTime * frameRate);
            if (frame >= 0 && frame < length)
                frames.Add(frame);
        }

        // Each ratio is divided by the beat count before summing, so the sum is the mean (at most 1)
        // and never accumulates a total that a narrow T cannot hold.
        if (frames.Count == 0) return NumOps.Zero;
        var ratios = Engine.TensorDivideScalar(
            Engine.TensorIndexSelect(onsetEnvelope, new Tensor<int>(frames.ToArray(), [frames.Count]), 0), maxEnvelope);
        return Engine.TensorSum(Engine.TensorDivideScalar(ratios, NumOps.FromDouble(beatTimes.Count)));
    }
}

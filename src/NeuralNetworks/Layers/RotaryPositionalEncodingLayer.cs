using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Implements Rotary Position Embedding (RoPE) as described by Su et al., 2021.
/// </summary>
/// <remarks>
/// <para>
/// RoPE encodes absolute position by rotating query and key vectors in 2D subspaces
/// using rotation matrices derived from position-dependent frequencies. The dot product
/// of rotated queries and keys naturally captures relative position information.
/// </para>
/// <para>
/// The rotation formula for each pair of dimensions (2i, 2i+1):
/// <code>
/// x'[2i]   = x[2i]   * cos(pos * freq_i) - x[2i+1] * sin(pos * freq_i)
/// x'[2i+1] = x[2i]   * sin(pos * freq_i) + x[2i+1] * cos(pos * freq_i)
/// where freq_i = 1 / theta^(2i / headDim)
/// </code>
/// </para>
/// <para><b>For Beginners:</b> RoPE is the most popular position encoding for modern LLMs.
///
/// Instead of adding position information to embeddings (like sinusoidal encoding),
/// RoPE rotates the query and key vectors based on their position. This means:
/// - The angle of rotation depends on the token's position
/// - When two tokens attend to each other, the rotation encodes their relative distance
/// - This works naturally with KV-caching (just rotate new tokens at their position)
///
/// Used by Llama 2/3, Mistral, Phi-3, Gemma, and most modern LLMs.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[LayerCategory(LayerCategory.Positional)]
[LayerTask(LayerTask.PositionalEncoding)]
[LayerProperty(IsTrainable = false, TestInputShape = "16, 8", TestConstructorArgs = "16, 8")]
// Rotates query/key pairs by position: shape-preserving at rank 2 [Time, Features]. Needs a real
// sequence axis to rotate against, so it is not declared rank-agnostic.
[TensorLayout(TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class RotaryPositionalEncodingLayer<T> : LayerBase<T>, IShapeContract
{
    private int _maxSequenceLength;
    private readonly int _headDimension;
    private readonly double _theta;

    // The rotation pairs still in use, as indices into the constructed head dimension's pairs (pair i rotates
    // dimensions 2i and 2i+1 by frequency i); null while all are. Structured pruning removes whole pairs, so the
    // remaining dimensions keep their own frequencies.
    private int[]? _keptPairs;

    // Hugging Face rope_scaling (llama3, longrope, yarn, ...): rescaled inverse frequencies and an attention factor
    // on cos and sin. Null for plain RoPE.
    private readonly RotaryScaling? _scaling;

    // The scaling's serialized text (RotaryScaling.Serialize), empty for plain RoPE: the restorable form the
    // generated clone/rebuild path carries, so a cloned layer keeps its scaled frequencies.
    private readonly string _serializedScaling;

    /// <summary>
    /// The cos and sin tables published together: cos[pos, i] = cos(pos * freq_i) and
    /// sin[pos, i] = sin(pos * freq_i), both [Length, headDimension / 2].
    /// </summary>
    /// <remarks>
    /// One immutable object swapped by a single reference write, so a reader that takes one snapshot
    /// always gets a cos and sin table of the same length. Publishing the two tables through two
    /// fields let a lock-free reader observe the grown cos table beside the old sin table.
    /// </remarks>
    private sealed class RopeCacheSnapshot
    {
        public RopeCacheSnapshot(Tensor<T> cos, Tensor<T> sin, int length, int regime = 0)
        {
            Cos = cos;
            Sin = sin;
            Length = length;
            Regime = regime;
        }

        /// <summary>The <see cref="RotaryScaling.FrequencyRegime"/> the tables were built for (0 without scaling).</summary>
        public int Regime { get; }

        public Tensor<T> Cos { get; }

        public Tensor<T> Sin { get; }

        public int Length { get; }
    }

    // Memoised tables for a deterministic function of position; recomputed on demand, never learned.
    [Scratch]
    private volatile RopeCacheSnapshot _caches;

    private readonly object _cacheLock = new();

    /// <inheritdoc />
    public override bool SupportsTraining => false; // Precomputed frequency caches, no trainable parameters

    /// <summary>
    /// Gets the head dimension this RoPE layer operates on.
    /// </summary>
    public int HeadDimension => RotatedDimension;

    /// <summary>The width rotated now: the constructed head dimension, or two per pair kept by structured pruning.</summary>
    private int RotatedDimension => _keptPairs is null ? _headDimension : 2 * _keptPairs.Length;

    /// <summary>The rotation pairs kept by structured pruning (indices into the constructed head dimension's pairs), or
    /// null while all are.</summary>
    internal IReadOnlyList<int>? KeptPairs => _keptPairs;

    /// <summary>
    /// Keeps only the rotation pairs <paramref name="pairs"/> lists (ascending indices into the pairs rotated now): the
    /// head dimension shrinks to two per pair, and each kept pair keeps its frequency.
    /// </summary>
    internal void KeepPairs(IReadOnlyList<int> pairs)
    {
        if (pairs is null) throw new ArgumentNullException(nameof(pairs));
        int current = RotatedDimension / 2;
        var kept = new int[pairs.Count];
        for (int i = 0; i < kept.Length; i++)
        {
            if (pairs[i] < 0 || pairs[i] >= current || i > 0 && pairs[i] <= pairs[i - 1])
                throw new ArgumentException($"Rotation pairs must be ascending indices in 0..{current - 1}.", nameof(pairs));
            kept[i] = _keptPairs is null ? pairs[i] : _keptPairs[pairs[i]];
        }
        int before = RotatedDimension;
        _keptPairs = kept.Length == _headDimension / 2 ? null : kept;
        ResizeChannelShapes(before, RotatedDimension, channelsFirst: false, input: true, output: true);
        lock (_cacheLock)
        {
            int length = _scaling is null ? _maxSequenceLength : Math.Min(_maxSequenceLength, _scaling.ShortRegimeLength);
            var (cos, sin) = BuildCacheRows(0, length, length);
            _caches = new RopeCacheSnapshot(cos, sin, Math.Max(0, length));
        }
    }

    /// <summary>
    /// Gets the base frequency parameter theta.
    /// </summary>
    public double Theta => _theta;

    /// <summary>
    /// Creates a new Rotary Position Embedding layer.
    /// </summary>
    /// <param name="maxSequenceLength">Initial maximum sequence length for pre-computation (auto-extends).</param>
    /// <param name="headDimension">Dimension of each attention head (must be even).</param>
    /// <param name="theta">Base frequency parameter (default: 10000.0, standard for Llama/Mistral).</param>
    public RotaryPositionalEncodingLayer(int maxSequenceLength, int headDimension, double theta = 10000.0)
        : this(maxSequenceLength, headDimension, theta, serializedScaling: string.Empty)
    {
    }

    /// <summary>
    /// Creates a RoPE layer whose frequencies follow a Hugging Face <c>rope_scaling</c> rule, with its attention factor
    /// on cos and sin (transformers multiplies both by <c>attention_scaling</c>).
    /// </summary>
    /// <param name="serializedScaling">The rule as <see cref="RotaryScaling.Serialize"/> text; empty for plain RoPE.</param>
    internal RotaryPositionalEncodingLayer(int maxSequenceLength, int headDimension, double theta, string serializedScaling)
        : base([maxSequenceLength, headDimension], [maxSequenceLength, headDimension])
    {
        if (headDimension % 2 != 0)
        {
            throw new ArgumentException(
                $"Head dimension must be even for RoPE rotation pairs. Got: {headDimension}",
                nameof(headDimension));
        }

        _maxSequenceLength = maxSequenceLength;
        _headDimension = headDimension;
        _theta = theta;
        if (serializedScaling is null) throw new ArgumentNullException(nameof(serializedScaling));
        _serializedScaling = serializedScaling;
        _scaling = serializedScaling.Length == 0 ? null : new RotaryScaling(serializedScaling);
        var scaling = _scaling;

        // A length-dependent scaling starts with the tables every sequence up to its short regime shares.
        int initialLength = scaling is null ? maxSequenceLength : Math.Min(maxSequenceLength, scaling.ShortRegimeLength);
        var (cos, sin) = BuildCacheRows(0, initialLength, initialLength);
        _caches = new RopeCacheSnapshot(cos, sin, Math.Max(0, initialLength));
    }

    /// <summary>The Hugging Face <c>rope_scaling</c> rule, or null for plain RoPE.</summary>
    internal RotaryScaling? Scaling => _scaling;

    /// <summary>The scaling as <see cref="RotaryScaling.Serialize"/> text; empty for plain RoPE.</summary>
    internal string SerializedScaling => _serializedScaling;

    /// <summary>The factor cos and sin are multiplied by (1 without scaling).</summary>
    internal double AttentionScaling => _scaling?.AttentionScaling ?? 1.0;

    /// <summary>The inverse frequency of each rotation pair for a sequence of <paramref name="sequenceLength"/> positions.</summary>
    internal double[] InverseFrequencies(int sequenceLength)
    {
        var all = _scaling is null
            ? RotaryFrequencies.Default(_theta, _headDimension)
            : _scaling.InverseFrequencies(_theta, _headDimension, sequenceLength);
        return _keptPairs is null ? all : _keptPairs.Select(pair => all[pair]).ToArray();
    }

    /// <summary>
    /// Builds the cos/sin cache rows for positions [startPos, endPos):
    /// angle[pos, i] = pos * freq_i with freq_i = 1 / theta^(2i / headDim).
    /// </summary>
    /// <param name="startPos">First position.</param>
    /// <param name="endPos">One past the last position.</param>
    /// <param name="sequenceLength">The sequence length the frequencies are evaluated for (length-dependent scaling).</param>
    private (Tensor<T> Cos, Tensor<T> Sin) BuildCacheRows(int startPos, int endPos, int sequenceLength)
    {
        var (cos, sin) = BuildAllPairRows(startPos, endPos, sequenceLength);
        if (_keptPairs is null || cos.Length == 0) return (cos, sin);
        // Only the kept pairs' columns: the remaining dimensions rotate exactly as before pruning.
        using var noGrad = new NoGradScope<T>();
        return (AiDotNet.Pruning.ChannelSlicing.Keep(cos, 1, _keptPairs), AiDotNet.Pruning.ChannelSlicing.Keep(sin, 1, _keptPairs));
    }

    /// <summary>The cos/sin rows for every pair of the constructed head dimension.</summary>
    private (Tensor<T> Cos, Tensor<T> Sin) BuildAllPairRows(int startPos, int endPos, int sequenceLength)
    {
        int halfDim = _headDimension / 2;
        int count = endPos - startPos;
        if (count <= 0 || halfDim <= 0)
        {
            int columns = _keptPairs?.Length ?? halfDim;
            return (new Tensor<T>([Math.Max(0, count), columns]), new Tensor<T>([Math.Max(0, count), columns]));
        }

        // The caches are constants built from fresh tensors, so they stay off the tape. They outlive the call, so they
        // are built outside any tensor arena and scope: built inside one (a constructor or a first forward run inside a
        // caller's arena), the arena recycled their memory at its next reset and the tables read whatever was written
        // there next (a trained model then predicted differently from its own clone).
        using var arena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        using var scope = TensorScope.Suspend();
        using var noGrad = new NoGradScope<T>();
        if (_scaling is not null)
        {
            // Scaled frequencies (computed in double, as the reference rules are) and the attention factor on both
            // tables, exactly as transformers' rotary embedding multiplies cos and sin by attention_scaling.
            var scaledFrequencies = new Tensor<double>(_scaling.InverseFrequencies(_theta, _headDimension, sequenceLength), new[] { halfDim });
            var scaledAngles = Engine.TensorOuter(Engine.TensorArange<double>(startPos, endPos, 1.0), scaledFrequencies);
            double attentionScaling = _scaling.AttentionScaling;
            var scaledCos = Engine.TensorCos(scaledAngles);
            var scaledSin = Engine.TensorSin(scaledAngles);
            if (attentionScaling != 1.0)
            {
                scaledCos = Engine.TensorMultiplyScalar(scaledCos, attentionScaling);
                scaledSin = Engine.TensorMultiplyScalar(scaledSin, attentionScaling);
            }
            return (scaledCos.Cast<T>(), scaledSin.Cast<T>());
        }

        var positions = Engine.TensorArange<T>(startPos, endPos, 1.0);                                // [count]
        var frequencies = Engine.TensorLogspace<T>(0.0, -(2.0 * (halfDim - 1)) / _headDimension, halfDim, _theta);
        var angles = Engine.TensorOuter(positions, frequencies);                                      // [count, halfDim]
        return (Engine.TensorCos(angles), Engine.TensorSin(angles));
    }

    /// <summary>
    /// Ensures the cache covers at least up to the specified sequence length.
    /// </summary>
    /// <summary>
    /// Ensures the cos/sin caches cover <paramref name="requiredLength"/> positions and returns them as
    /// <c>[maxSeq, headDim/2]</c> tensors laid out for the fused interleaved-RoPE engine op
    /// (<see cref="AiDotNet.Tensors.Engines.IEngine.ApplyRoPEInterleaved"/>). Lets a caller apply RoPE as a
    /// single device-agnostic (and, on GPU, graph-recordable) op instead of this layer's managed rotation.
    /// </summary>
    public (Tensor<T> Cos, Tensor<T> Sin) GetInterleavedCaches(int requiredLength)
    {
        var caches = EnsureCacheLength(requiredLength);
        return (caches.Cos, caches.Sin);
    }

    /// <summary>
    /// Returns a cache snapshot covering at least <paramref name="requiredLength"/> positions, growing and
    /// publishing a new one under the lock when needed. Callers use both tables from the one snapshot.
    /// </summary>
    private RopeCacheSnapshot EnsureCacheLength(int requiredLength)
    {
        // A length-dependent scaling (LongRoPE, dynamic NTK) evaluates its frequencies for the length being read.
        int regime = _scaling?.FrequencyRegime(requiredLength) ?? 0;
        var caches = _caches;
        if (requiredLength <= caches.Length && regime == caches.Regime)
            return caches;

        lock (_cacheLock)
        {
            caches = _caches;
            if (requiredLength <= caches.Length && regime == caches.Regime)
                return caches;

            if (regime != caches.Regime)
            {
                // Other frequencies: rebuild every row rather than appending to tables of another regime.
                var (regimeCos, regimeSin) = BuildCacheRows(0, requiredLength, requiredLength);
                var rebuilt = new RopeCacheSnapshot(regimeCos, regimeSin, requiredLength, regime);
                _caches = rebuilt;
                _maxSequenceLength = requiredLength;
                return rebuilt;
            }

            // Without a length-dependent scaling the rows do not depend on the requested length, so the tables grow
            // geometrically (at least doubling): decoding that keeps advancing the absolute position (a sliding-window
            // KV cache) then reallocates them a logarithmic number of times, not on every token. A length-dependent
            // scaling keeps the exact length, since its frequencies are evaluated for the length being read.
            int newLength = requiredLength;
            if (_scaling is null)
            {
                long doubled = Math.Max(1L, 2L * caches.Length);
                newLength = (int)Math.Min(int.MaxValue, Math.Max(requiredLength, doubled));
            }

            // Keep the existing rows and append the new positions; both tables are complete before
            // the single reference write that publishes them.
            var (extraCos, extraSin) = BuildCacheRows(caches.Length, newLength, requiredLength);
            Tensor<T> newCos;
            Tensor<T> newSin;
            using (AiDotNet.Tensors.Helpers.TensorArena.Suspend())
            using (TensorScope.Suspend())
            using (new NoGradScope<T>())
            {
                newCos = Engine.TensorConcatenate(new[] { caches.Cos, extraCos }, 0);
                newSin = Engine.TensorConcatenate(new[] { caches.Sin, extraSin }, 0);
            }

            var grown = new RopeCacheSnapshot(newCos, newSin, newLength, regime);
            _caches = grown;
            _maxSequenceLength = newLength;
            return grown;
        }
    }

    /// <summary>
    /// Applies RoPE rotation to query and key tensors.
    /// </summary>
    /// <param name="queries">Query tensor with shape [..., seqLen, headDim].</param>
    /// <param name="keys">Key tensor with shape [..., seqLen, headDim].</param>
    /// <param name="startPosition">Starting position offset (for incremental decoding with KV-cache).</param>
    /// <returns>Tuple of rotated (queries, keys) with the same shapes.</returns>
    public (Tensor<T> RotatedQueries, Tensor<T> RotatedKeys) ApplyRoPE(
        Tensor<T> queries, Tensor<T> keys, int startPosition = 0)
    {
        if (startPosition < 0)
        {
            throw new ArgumentOutOfRangeException(
                nameof(startPosition),
                $"startPosition must be non-negative. Got: {startPosition}.");
        }

        int rank = queries.Shape.Length;
        int seqLen = queries.Shape[rank - 2];
        int headDim = queries.Shape[rank - 1];

        if (headDim != RotatedDimension)
        {
            throw new ArgumentException(
                $"Expected head dimension {RotatedDimension}, got {headDim}.");
        }

        // Validate key tensor shape matches query head dimension
        int keyHeadDim = keys.Shape[keys.Shape.Length - 1];
        if (keyHeadDim != RotatedDimension)
        {
            throw new ArgumentException(
                $"Key head dimension ({keyHeadDim}) must match query head dimension ({RotatedDimension}).",
                nameof(keys));
        }

        int endPosition = startPosition + seqLen;
        var caches = EnsureCacheLength(endPosition);

        // Route the rotation through the engine primitive. Besides using the same optimized
        // CPU/GPU implementation as decoder inference, ApplyRoPEInterleaved records its inverse
        // rotation on an active gradient tape. The former scalar-copy implementation returned
        // detached tensors and silently discarded every Q/K contribution during tape training.
        var rotatedQ = Engine.ApplyRoPEInterleaved(
            queries, caches.Cos, caches.Sin, startPosition);
        var rotatedK = Engine.ApplyRoPEInterleaved(
            keys, caches.Cos, caches.Sin, startPosition);

        return (rotatedQ, rotatedK);
    }

    /// <summary>
    /// Applies inverse RoPE rotation to query and key gradients (for backward pass).
    /// Since RoPE rotation is orthogonal, the inverse is rotation by the negative angle.
    /// </summary>
    /// <param name="gradQuery">Gradient tensor for queries in the rotated space.</param>
    /// <param name="gradKey">Gradient tensor for keys in the rotated space.</param>
    /// <param name="startPosition">Starting position offset (must match the forward pass).</param>
    /// <returns>Tuple of un-rotated (gradQuery, gradKey) with the same shapes.</returns>
    public (Tensor<T> GradQuery, Tensor<T> GradKey) ApplyInverseRoPE(
        Tensor<T> gradQuery, Tensor<T> gradKey, int startPosition = 0)
    {
        int seqLen = gradQuery.Shape[gradQuery.Shape.Length - 2];
        int endPosition = startPosition + seqLen;
        var caches = EnsureCacheLength(endPosition);

        var unrotatedGradQ = InverseRotateTensor(gradQuery, startPosition, caches);
        var unrotatedGradK = InverseRotateTensor(gradKey, startPosition, caches);

        return (unrotatedGradQ, unrotatedGradK);
    }

    /// <summary>
    /// Applies inverse RoPE rotation (for backward pass).
    /// Since rotation is orthogonal, the inverse is simply rotating by -angle.
    /// </summary>
    private Tensor<T> InverseRotateTensor(Tensor<T> input, int startPosition, RopeCacheSnapshot caches)
    {
        // Inverse rotation: use -sin (transpose of rotation matrix)
        // x'[2i]   = x[2i] * cos + x[2i+1] * sin
        // x'[2i+1] = -x[2i] * sin + x[2i+1] * cos
        // i.e. the forward interleaved rotation with the sine table negated. Manual backward
        // into a fresh tensor, as master: not recorded on the tape.
        using var noGrad = new NoGradScope<T>();
        return Engine.ApplyRoPEInterleaved(input, caches.Cos, Engine.TensorNegate(caches.Sin), startPosition);
    }

    /// <summary>
    /// Forward pass applies RoPE rotation to the input tensor.
    /// </summary>
    /// <param name="input">Input tensor with shape [..., seqLen, headDim].</param>
    /// <returns>Rotated tensor with the same shape.</returns>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        int rank = input.Shape.Length;
        if (rank < 2)
        {
            throw new ArgumentException(
                $"RoPE input rank must be at least 2 ([..., sequence, head dimension]); got rank {rank}.",
                nameof(input));
        }

        int headDim = input.Shape[rank - 1];
        if (headDim != RotatedDimension)
        {
            throw new ArgumentException(
                $"RoPE expected head dimension {RotatedDimension}, got {headDim}.",
                nameof(input));
        }

        int seqLen = input.Shape[rank - 2];
        var caches = EnsureCacheLength(seqLen);

        return Engine.ApplyRoPEInterleaved(input, caches.Cos, caches.Sin, startPosition: 0);
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        // Cache is stateless across sequences
    }
}

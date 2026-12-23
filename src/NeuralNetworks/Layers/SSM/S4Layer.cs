using AiDotNet.Enums;
using AiDotNet.Attributes;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines.Compilation;

namespace AiDotNet.NeuralNetworks.Layers.SSM;

/// <summary>
/// The S4 block of Gu, Goel and Re (ICLR 2022): a structured state space convolution over the sequence,
/// a skip term D, a GELU and a gated (GLU) output projection.
/// </summary>
/// <remarks>
/// <para>
/// Every one of the H channels holds its own single-input single-output state space model of state size N,
/// <c>x'(t) = A x(t) + B u(t)</c>, <c>y(t) = C x(t) + D u(t)</c>. A and B start from a HiPPO matrix (LegS
/// by default), and A is held in the paper's normal-plus-low-rank form <c>A = A_N - P^T P</c>, where
/// <c>A_N</c> is the normal part and P the rank-r correction (Gu et al. 2022, Sec. 3.1, the parameterization
/// of the reference <c>SSMKernel</c> classes). The step size is learned per channel as log(dt), drawn
/// log-uniformly from [dtMin, dtMax] = [0.001, 0.1].
/// </para>
/// <para>
/// The continuous system is discretized (bilinear by default, as in the paper; zero-order hold on request),
/// and the length-L convolution kernel <c>K = (C B', C A' B', ..., C A'^(L-1) B')</c> is computed from the
/// discretized A' and B' by repeated squaring. The input is then convolved causally with K through the FFT, in
/// O(H L log L), as the reference <c>FFTConv</c> does. This is the dense evaluation of the S4 kernel (the reference
/// <c>SSMKernelDense</c>/<c>SSMKernelReal</c>): it computes the same kernel as the paper's Cauchy/FFT
/// algorithm, at O(H (N^3 log L + N L)) cost instead of O(H (N + L) log(N + L)).
/// </para>
/// <para>
/// The block then applies GELU and the output linear map of the reference <c>S4Block</c>
/// (<c>final_act='glu'</c>): a Linear(H, 2H) whose halves gate each other, <c>a * sigmoid(g)</c>.
/// Normalization, dropout and the residual connection belong to the surrounding model.
/// </para>
/// <para><b>For Beginners:</b> S4 reads a whole sequence through a long, learned filter. The filter is not
/// stored directly: it is generated from a small continuous-time "memory" system (HiPPO) that is designed to
/// remember the past of a signal well, which is what lets S4 model very long sequences.
/// </para>
/// <para>
/// <b>Reference:</b> Gu, Goel and Re, "Efficiently Modeling Long Sequences with Structured State Spaces",
/// ICLR 2022. https://arxiv.org/abs/2111.00396
/// </para>
/// </remarks>
/// <example>
/// <code>
/// using AiDotNet.NeuralNetworks.Layers.SSM;
/// using AiDotNet.Tensors.LinearAlgebra;
///
/// // 16 channels, each a HiPPO-LegS state space model of state size 8, over sequences of 32 steps.
/// var layer = new S4Layer&lt;double&gt;(sequenceLength: 32, modelDimension: 16, stateDimension: 8);
/// var output = layer.Forward(new Tensor&lt;double&gt;(new[] { 2, 32, 16 }));   // [batch, sequence, channels]
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[LayerCategory(LayerCategory.StateSpaceModel)]
[LayerTask(LayerTask.SequenceModeling)]
[LayerTask(LayerTask.TemporalProcessing)]
[LayerProperty(IsTrainable = true, Cost = ComputeCost.High, TestInputShape = "4, 8", TestConstructorArgs = "4, 8, 4")]
// Shape-preserving, with this folder's convention: seqLen = Shape[rank-2], modelDim = Shape[rank-1].
[TensorLayout(TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class S4Layer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _sequenceLength;
    private readonly int _modelDimension;
    private readonly int _stateDimension;
    private readonly S4HippoMethod _hippoMethod;
    private readonly S4Discretization _discretizationMethod;
    private readonly bool _useLowRankCorrection;
    private readonly int _lowRankRank;
    private readonly double _dtMin;
    private readonly double _dtMax;
    private double? _stateSpaceMaxLearningRate;

    // Normal part of A, one N x N matrix per channel: [H, N, N].
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _normalA;

    // Low-rank correction P, [H, r, N]; A = A_N - P^T P. Null when the correction is disabled.
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T>? _lowRankP;

    // B: [H, N].
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _inputMatrix;

    // C: [H, N].
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _outputMatrix;

    // D: [H].
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _skip;

    // log(dt): [H].
    [TrainableParameter(Role = PersistentTensorRole.ScaleParameters)]
    private Tensor<T> _logStep;

    // Output linear map of the S4 block, Linear(H, 2H) stored as [H, 2H] for x @ W.
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _outputWeights;

    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _outputBias;

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    /// <summary>Gets the sequence length the layer was built for (the kernel follows the input's length).</summary>
    public int SequenceLength => _sequenceLength;

    /// <summary>Gets the number of channels H.</summary>
    public int ModelDimension => _modelDimension;

    /// <summary>Gets the state size N of each channel's state space model.</summary>
    public int StateDimension => _stateDimension;

    /// <summary>Gets the HiPPO matrix A and B start from.</summary>
    public S4HippoMethod HippoMethod => _hippoMethod;

    /// <summary>Gets the discretization of the continuous-time model.</summary>
    public S4Discretization DiscretizationMethod => _discretizationMethod;

    /// <summary>Gets whether A carries the low-rank correction (A = A_N - P^T P) or only its normal part.</summary>
    public bool UseLowRankCorrection => _useLowRankCorrection;

    /// <summary>Gets the rank r of the low-rank correction.</summary>
    public int LowRankRank => _lowRankRank;

    /// <summary>
    /// The largest learning rate applied to the state space parameters (A, P, B and log dt), or null to train
    /// them at the optimizer's rate. C, D and the output projection always train at the optimizer's rate.
    /// </summary>
    /// <remarks>
    /// Gu et al. 2022 (Sec. 4) cap the learning rate of these parameters at 0.001; the reference
    /// implementation registers them with their own <c>lr</c>.
    /// </remarks>
    public double? StateSpaceMaxLearningRate
    {
        get => _stateSpaceMaxLearningRate;
        set
        {
            if (value is { } cap && (!(cap > 0) || double.IsInfinity(cap)))
                throw new ArgumentOutOfRangeException(nameof(value), "A maximum learning rate must be positive and finite.");
            if (_stateSpaceMaxLearningRate != value)
            {
                _stateSpaceMaxLearningRate = value;
                NoteLearningRatePolicyChanged();
            }
        }
    }

    /// <summary>
    /// Creates an S4 block.
    /// </summary>
    /// <param name="sequenceLength">Sequence length L of the inputs the layer is built for.</param>
    /// <param name="modelDimension">Channels H. Paper default: 256.</param>
    /// <param name="stateDimension">State size N per channel. Paper default: 64.</param>
    /// <param name="hippoMethod">HiPPO initialization of A and B. Paper default: <see cref="S4HippoMethod.LegS"/>.</param>
    /// <param name="discretizationMethod">Discretization. Paper default: <see cref="S4Discretization.Bilinear"/>.</param>
    /// <param name="useLowRankCorrection">Whether A keeps the low-rank term of its normal-plus-low-rank form.</param>
    /// <param name="lowRankRank">Rank r of the correction (1 by default; <see cref="S4HippoMethod.LegT"/> needs 2).</param>
    /// <param name="dtMin">Lower end of the log-uniform step-size initialization. Paper default: 0.001.</param>
    /// <param name="dtMax">Upper end of the log-uniform step-size initialization. Paper default: 0.1.</param>
    /// <param name="stateSpaceMaxLearningRate">
    /// The largest learning rate for the state space parameters; see <see cref="StateSpaceMaxLearningRate"/>.
    /// </param>
    public S4Layer(
        [LayerState] int sequenceLength,
        [LayerState] int modelDimension = 256,
        [LayerState] int stateDimension = 64,
        [LayerState] S4HippoMethod hippoMethod = S4HippoMethod.LegS,
        [LayerState] S4Discretization discretizationMethod = S4Discretization.Bilinear,
        [LayerState] bool useLowRankCorrection = true,
        [LayerState] int lowRankRank = 1,
        [LayerState] double dtMin = 0.001,
        [LayerState] double dtMax = 0.1,
        [LayerState] double? stateSpaceMaxLearningRate = null)
        : base([sequenceLength, modelDimension], [sequenceLength, modelDimension])
    {
        if (sequenceLength <= 0)
            throw new ArgumentOutOfRangeException(nameof(sequenceLength), "The sequence length must be positive.");
        if (modelDimension <= 0)
            throw new ArgumentOutOfRangeException(nameof(modelDimension), "The model dimension must be positive.");
        if (stateDimension <= 0)
            throw new ArgumentOutOfRangeException(nameof(stateDimension), "The state dimension must be positive.");
        if (lowRankRank <= 0)
            throw new ArgumentOutOfRangeException(nameof(lowRankRank), "The low-rank correction rank must be positive.");
        if (!(dtMin > 0) || !(dtMax >= dtMin) || double.IsInfinity(dtMax))
            throw new ArgumentOutOfRangeException(nameof(dtMin), "The step-size range needs 0 < dtMin <= dtMax < infinity.");

        _sequenceLength = sequenceLength;
        _modelDimension = modelDimension;
        _stateDimension = stateDimension;
        if (!Enum.IsDefined(typeof(S4HippoMethod), hippoMethod))
            throw new ArgumentOutOfRangeException(nameof(hippoMethod), hippoMethod, "Unknown HiPPO method.");
        if (!Enum.IsDefined(typeof(S4Discretization), discretizationMethod))
            throw new ArgumentOutOfRangeException(nameof(discretizationMethod), discretizationMethod, "Unknown discretization.");
        _hippoMethod = hippoMethod;
        _discretizationMethod = discretizationMethod;
        if (hippoMethod == S4HippoMethod.Fourier && stateDimension % 2 != 0)
            throw new ArgumentException("The Fourier HiPPO matrix pairs sine and cosine states, so N must be even.", nameof(stateDimension));
        if (hippoMethod == S4HippoMethod.LegT && lowRankRank < 2)
            throw new ArgumentException("The LegT matrix needs a low-rank correction of rank 2 or more.", nameof(lowRankRank));
        _useLowRankCorrection = useLowRankCorrection;
        _lowRankRank = lowRankRank;
        _dtMin = dtMin;
        _dtMax = dtMax;
        StateSpaceMaxLearningRate = stateSpaceMaxLearningRate;

        int h = modelDimension, n = stateDimension;
        _normalA = new Tensor<T>([h, n, n]);
        _lowRankP = useLowRankCorrection ? new Tensor<T>([h, lowRankRank, n]) : null;
        _inputMatrix = new Tensor<T>([h, n]);
        _outputMatrix = new Tensor<T>([h, n]);
        _skip = new Tensor<T>([h]);
        _logStep = new Tensor<T>([h]);
        _outputWeights = new Tensor<T>([h, 2 * h]);
        _outputBias = new Tensor<T>([2 * h]);

        InitializeParameters(Random);
        // A seed assigned after construction (a caller-built layer adopted by a seeded network) redraws these.
        NoteConstructorInitialization(ConstructionTensors());
    }

    // The tensors the constructor fills, in the order it fills them.
    private Tensor<T>[] ConstructionTensors() => _lowRankP is null
        ? new[] { _normalA, _inputMatrix, _outputMatrix, _skip, _logStep, _outputWeights, _outputBias }
        : new[] { _normalA, _lowRankP, _inputMatrix, _outputMatrix, _skip, _logStep, _outputWeights, _outputBias };

    /// <summary>
    /// Redoes the constructor's draw from a seed assigned after construction, so two untouched layers given the same
    /// seed hold the same initial weights. Parameters trained, loaded or set since construction are kept.
    /// </summary>
    protected override void OnRandomSeedAssigned()
    {
        // The base constructor can assign a seed before this layer's tensors exist.
        if (_normalA is null) return;
        var drawn = ConstructionTensors();
        if (TryBeginSeededReinitialization(drawn, out var random))
        {
            InitializeParameters(random);
            CompleteSeededReinitialization(drawn);
        }
    }

    /// <summary>
    /// The HiPPO transition (A, B) of the reference <c>hippo.transition</c>, as row-major N x N and N arrays.
    /// </summary>
    internal static (double[] A, double[] B) HippoTransition(S4HippoMethod method, int n)
    {
        var a = new double[n * n];
        var b = new double[n];
        switch (method)
        {
            case S4HippoMethod.LegS:
                // A = T M T^-1 with M[i,j] = -(2j+1 if i >= j) + i*[i == j] and T = diag(sqrt(2i+1)): the reference's
                // np.where(row >= col, r, 0) broadcasts r = 2q+1 along the column index.
                for (int i = 0; i < n; i++)
                {
                    b[i] = Math.Sqrt(2 * i + 1);
                    for (int j = 0; j < n; j++)
                    {
                        double m = -((i >= j ? 2 * j + 1 : 0) - (i == j ? i : 0));
                        a[i * n + j] = Math.Sqrt(2 * i + 1) * m / Math.Sqrt(2 * j + 1);
                    }
                }
                break;
            case S4HippoMethod.LegT:
                // A = -0.5 R[i] * (i < j ? (-1)^(i-j) : 1) * R[j], B = 0.5 R, R = sqrt(2i+1).
                for (int i = 0; i < n; i++)
                {
                    b[i] = 0.5 * Math.Sqrt(2 * i + 1);
                    for (int j = 0; j < n; j++)
                    {
                        double sign = i < j ? ((j - i) % 2 == 0 ? 1.0 : -1.0) : 1.0;
                        a[i * n + j] = -0.5 * Math.Sqrt(2 * i + 1) * sign * Math.Sqrt(2 * j + 1);
                    }
                }
                break;
            case S4HippoMethod.LagT:
                // A = I/2 - tril(ones), B = ones (beta = 1).
                for (int i = 0; i < n; i++)
                {
                    b[i] = 1.0;
                    for (int j = 0; j <= i; j++)
                        a[i * n + j] = (i == j ? 0.5 : 0.0) - 1.0;
                }
                break;
            default:
                // fourier: A = pi (-diag(d, 1) + diag(d, -1)) - B B^T with d = (0, 1, 1, 2, 2, ...)[1:] interleaved.
                var d = new double[Math.Max(0, n - 1)];
                for (int k = 0; k < d.Length; k++)
                {
                    int flat = k + 1; // stack([zeros(N/2), freqs], -1).reshape(-1)[1:]
                    d[k] = flat % 2 == 0 ? 0.0 : flat / 2;
                }

                for (int i = 0; i < n; i++)
                    b[i] = i == 0 ? 1.0 : (i % 2 == 0 ? Math.Sqrt(2.0) : 0.0);
                for (int k = 0; k < d.Length; k++)
                {
                    a[k * n + k + 1] = -Math.PI * d[k];
                    a[(k + 1) * n + k] = Math.PI * d[k];
                }

                for (int i = 0; i < n; i++)
                    for (int j = 0; j < n; j++)
                        a[i * n + j] -= b[i] * b[j];
                break;
        }

        return (a, b);
    }

    /// <summary>
    /// The low-rank correction P (r x N, row-major) of the reference <c>hippo.rank_correction</c>, for which
    /// <c>A + P^T P</c> is normal. Rows past the method's own rank are zero.
    /// </summary>
    internal static double[] HippoRankCorrection(S4HippoMethod method, int n, int rank)
    {
        var p = new double[rank * n];
        switch (method)
        {
            case S4HippoMethod.LegS:
                for (int j = 0; j < n; j++) p[j] = Math.Sqrt(0.5 + j);
                break;
            case S4HippoMethod.LegT:
                for (int j = 0; j < n; j++)
                {
                    double value = Math.Sqrt(1 + 2 * j) * Math.Sqrt(0.5);
                    if (j % 2 == 1) p[j] = value;      // P0 zeroes the even entries
                    else p[n + j] = value;             // P1 zeroes the odd entries
                }
                break;
            case S4HippoMethod.LagT:
                for (int j = 0; j < n; j++) p[j] = Math.Sqrt(0.5);
                break;
            default:
                for (int j = 0; j < n; j++) p[j] = j == 0 ? 1.0 : (j % 2 == 0 ? Math.Sqrt(2.0) : 0.0);
                break;
        }

        return p;
    }

    private void InitializeParameters(Random random)
    {
        int h = _modelDimension, n = _stateDimension, r = _lowRankRank;
        var (a, b) = HippoTransition(_hippoMethod, n);
        var p = HippoRankCorrection(_hippoMethod, n, r);

        // A_N = A + P^T P, so that A = A_N - P^T P reproduces the HiPPO matrix exactly at initialization.
        var normal = (double[])a.Clone();
        for (int k = 0; k < r; k++)
            for (int i = 0; i < n; i++)
                for (int j = 0; j < n; j++)
                    normal[i * n + j] += p[k * n + i] * p[k * n + j];

        // Without the correction the layer keeps only the normal part, A = A_N.
        CopyInto(_normalA, Repeat(normal, h), [h, n, n]);
        if (_lowRankP is not null)
            CopyInto(_lowRankP, Repeat(p, h), [h, r, n]);
        CopyInto(_inputMatrix, Repeat(b, h), [h, n]);

        // C ~ N(0, 1) and D ~ N(0, 1), as torch.randn in the reference.
        CopyInto(_outputMatrix, Normal(h * n, random), [h, n]);
        CopyInto(_skip, Normal(h, random), [h]);

        // log dt ~ U[log dtMin, log dtMax].
        double logMin = Math.Log(_dtMin), logMax = Math.Log(_dtMax);
        var logStep = new double[h];
        for (int i = 0; i < h; i++) logStep[i] = logMin + random.NextDouble() * (logMax - logMin);
        CopyInto(_logStep, logStep, [h]);

        // nn.Linear default: weight and bias ~ U(-1/sqrt(fan_in), 1/sqrt(fan_in)).
        double bound = 1.0 / Math.Sqrt(h);
        CopyInto(_outputWeights, Uniform(h * 2 * h, bound, random), [h, 2 * h]);
        CopyInto(_outputBias, Uniform(2 * h, bound, random), [2 * h]);
    }

    private static double[] Repeat(double[] block, int times)
    {
        var result = new double[block.Length * times];
        for (int t = 0; t < times; t++) Array.Copy(block, 0, result, t * block.Length, block.Length);
        return result;
    }

    private static double[] Normal(int count, Random random)
    {
        var result = new double[count];
        for (int i = 0; i < count; i++)
        {
            double u1 = 1.0 - random.NextDouble();
            double u2 = random.NextDouble();
            result[i] = Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
        }

        return result;
    }

    private static double[] Uniform(int count, double bound, Random random)
    {
        var result = new double[count];
        for (int i = 0; i < count; i++) result[i] = (2.0 * random.NextDouble() - 1.0) * bound;
        return result;
    }

    private void CopyInto(Tensor<T> target, double[] values, int[] shape)
        => Engine.TensorCopy(new Tensor<double>(values, shape).Cast<T>(), target);

    /// <inheritdoc/>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        int rank = input.Shape.Length;
        if (rank < 2)
            throw new ArgumentException("S4Layer expects [sequence, channels] or [batch, ..., sequence, channels].", nameof(input));
        int seqLen = input.Shape[rank - 2];
        int channels = input.Shape[rank - 1];
        if (channels != _modelDimension)
            throw new ArgumentException($"Expected {_modelDimension} channels, got {channels}.", nameof(input));
        int batch = 1;
        for (int d = 0; d < rank - 2; d++) batch *= input.Shape[d];

        var kernel = ComputeKernel(seqLen);                                              // [H, L]

        // Causal convolution y_t = sum_{j <= t} K_j u_{t-j}.
        var u = Engine.TensorPermute(Engine.Reshape(input, [batch, seqLen, _modelDimension]), [0, 2, 1]); // [B, H, L]
        var y = CausalConvolution(u, kernel);
        y = Engine.TensorAdd(y, Engine.TensorMultiply(u, Engine.Reshape(_skip, [1, _modelDimension, 1])));
        y = Engine.TensorPermute(y, [0, 2, 1]);                                                         // [B, L, H]

        // Exact (erf) GELU, nn.GELU's default.
        var gelu = Engine.TensorMultiply(
            Engine.TensorMultiplyScalar(y, NumOps.FromDouble(0.5)),
            Engine.TensorAddScalar(Engine.TensorErf(Engine.TensorMultiplyScalar(y, NumOps.FromDouble(1.0 / Math.Sqrt(2.0)))), NumOps.One));

        // Output linear Linear(H, 2H) followed by GLU over the last axis: a * sigmoid(g).
        var flat = Engine.Reshape(gelu, [batch * seqLen, _modelDimension]);
        var projected = Engine.TensorAdd(Engine.TensorMatMul(flat, _outputWeights), Engine.Reshape(_outputBias, [1, 2 * _modelDimension]));
        var value = Engine.TensorNarrow(projected, 1, 0, _modelDimension);
        var gate = Engine.TensorNarrow(projected, 1, _modelDimension, _modelDimension);
        var output = Engine.TensorMultiply(value, Engine.TensorSigmoid(gate));

        return Engine.Reshape(output, (int[])input._shape.Clone());
    }

    // On the CPU the kernel and the convolution are single tape entries. Their backward pass materializes arrays, which a
    // further derivative would take for constants, so a backward pass that is itself recorded (createGraph) differentiates
    // the engine operations instead. That is decided when it runs: a tape may ask for higher orders after the forward pass.
    private bool UsesCpuOperations => Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive;

    // Zero-padding both sides to a power of two of at least 2L - 1 keeps the circular convolution of the transform from
    // wrapping into the first L outputs.
    private static int TransformSize(int length)
    {
        int size = 2;
        while (size < 2 * length - 1) size *= 2;
        return size;
    }

    /// <summary>
    /// Convolves the signal [B, H, L] with the kernel [H, L] over the last axis, each output reading no later input.
    /// </summary>
    internal Tensor<T> CausalConvolution(Tensor<T> signal, Tensor<T> kernel)
        => UsesCpuOperations
            ? S4CpuOperations.CausalConvolution(Engine, signal, kernel, TransformSize(signal.Shape[2]),
                () => CausalConvolutionWithEngine(signal, kernel))
            : CausalConvolutionWithEngine(signal, kernel);

    /// <summary>
    /// <see cref="CausalConvolution"/> through batched engine operations.
    /// </summary>
    internal Tensor<T> CausalConvolutionWithEngine(Tensor<T> signal, Tensor<T> kernel)
    {
        int length = signal.Shape[2], size = TransformSize(length);
        int bins = size / 2 + 1;

        (Tensor<T> Real, Tensor<T> Imaginary) Spectrum(Tensor<T> x)
        {
            var spectrum = Engine.RFFT(Engine.TensorConstantPad(x, [0, size - length], NumOps.Zero)); // interleaved
            var pairs = Engine.Reshape(spectrum, [x.Shape[0], x.Shape[1], bins, 2]);
            return (Engine.TensorNarrow(pairs, 3, 0, 1), Engine.TensorNarrow(pairs, 3, 1, 1));
        }

        var (signalReal, signalImaginary) = Spectrum(signal);
        var (kernelReal, kernelImaginary) = Spectrum(Engine.Reshape(kernel, [1, _modelDimension, length]));
        var real = Engine.TensorSubtract(Engine.TensorMultiply(signalReal, kernelReal),
            Engine.TensorMultiply(signalImaginary, kernelImaginary));
        var imaginary = Engine.TensorAdd(Engine.TensorMultiply(signalReal, kernelImaginary),
            Engine.TensorMultiply(signalImaginary, kernelReal));
        var product = Engine.Reshape(Engine.TensorConcatenate([real, imaginary], axis: 3),
            [signal.Shape[0], signal.Shape[1], 2 * bins]);
        return Engine.IRFFT(product, length);
    }

    /// <summary>
    /// Computes the S4 convolution kernel K[h, l] = C_h A'_h^l B'_h for l &lt; <paramref name="length"/> from
    /// the discretized state space parameters.
    /// </summary>
    internal Tensor<T> ComputeKernel(int length)
    {
        if (length <= 0) throw new ArgumentOutOfRangeException(nameof(length));
        // The backward pass must read the tensors of this forward pass, even if the layer has been given others since.
        Tensor<T> normalA = _normalA, input = _inputMatrix, output = _outputMatrix, logStep = _logStep;
        var lowRankP = _lowRankP;
        return UsesCpuOperations
            ? S4CpuOperations.Compute(normalA, lowRankP, input, output, logStep, _discretizationMethod, length,
                () => ComputeKernelWithEngine(normalA, lowRankP, input, output, logStep, length))
            : ComputeKernelWithEngine(length);
    }

    /// <summary>
    /// <see cref="ComputeKernel"/> through batched engine operations.
    /// </summary>
    internal Tensor<T> ComputeKernelWithEngine(int length)
        => ComputeKernelWithEngine(_normalA, _lowRankP, _inputMatrix, _outputMatrix, _logStep, length);

    private Tensor<T> ComputeKernelWithEngine(Tensor<T> normalA, Tensor<T>? lowRankP, Tensor<T> inputMatrix,
        Tensor<T> outputMatrix, Tensor<T> logStep, int length)
    {
        int h = _modelDimension, n = _stateDimension;

        var a = normalA;
        if (lowRankP is { } p)
            a = Engine.TensorSubtract(a, Engine.BatchMatMul(Engine.TensorPermute(p, [0, 2, 1]), p));   // A_N - P^T P

        var step = Engine.Reshape(Engine.TensorExp(logStep), [h, 1, 1]);
        var b = Engine.Reshape(inputMatrix, [h, n, 1]);
        var (discreteA, discreteB) = _discretizationMethod == S4Discretization.ZOH
            ? DiscretizeZeroOrderHold(a, b, step)
            : DiscretizeBilinear(a, b, step);

        // K[i m + j] = (C A'^(i m)) (A'^j B'): m columns and ceil(L / m) rows, each doubled with the same repeated squaring
        // as the reference krylov(), instead of its N x L matrix of every A'^l B'.
        int columns = 1;
        while (columns * columns < length) columns *= 2;
        int rows = (length + columns - 1) / columns;

        var power = discreteA;
        var right = discreteB;                                                           // [H, N, m]
        for (int have = 1; have < columns; have *= 2)
        {
            right = Engine.TensorConcatenate([right, Engine.BatchMatMul(power, right)], axis: 2);
            if (2 * have < columns || rows > 1) power = Engine.BatchMatMul(power, power);
        }

        var left = Engine.Reshape(outputMatrix, [h, 1, n]);                             // [H, rows, N]
        for (int have = 1; have < rows; have *= 2)
        {
            int take = Math.Min(have, rows - have);
            var next = Engine.BatchMatMul(take == have ? left : Engine.TensorNarrow(left, 1, 0, take), power);
            left = Engine.TensorConcatenate([left, next], axis: 1);
            if (2 * have < rows) power = Engine.BatchMatMul(power, power);
        }

        var kernel = Engine.Reshape(Engine.BatchMatMul(left, right), [h, rows * columns]);
        return rows * columns == length ? kernel : Engine.TensorNarrow(kernel, 1, 0, length); // [H, L]
    }

    private Tensor<T> BatchedIdentity(int n)
        => Engine.TensorBroadcastTo(Engine.Reshape(Engine.TensorEye<T>(n), [1, n, n]), [_modelDimension, n, n]);

    // Bilinear (Tustin): A' = (I - dt/2 A)^-1 (I + dt/2 A), B' = dt (I - dt/2 A)^-1 B.
    private (Tensor<T> A, Tensor<T> B) DiscretizeBilinear(Tensor<T> a, Tensor<T> b, Tensor<T> step)
    {
        int n = _stateDimension;
        var identity = BatchedIdentity(n);
        var halfStepA = Engine.TensorMultiply(a, Engine.TensorMultiplyScalar(step, NumOps.FromDouble(0.5)));
        var backward = Engine.TensorSubtract(identity, halfStepA);
        var forward = Engine.TensorAdd(identity, halfStepA);
        var solution = LinalgDispatch<T>.Solve(backward, Engine.TensorConcatenate([forward, b], axis: 2));
        var discreteA = Engine.TensorNarrow(solution, 2, 0, n);
        var discreteB = Engine.TensorMultiply(Engine.TensorNarrow(solution, 2, n, 1), step);
        return (discreteA, discreteB);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// The kernel is C A'^k B' for k up to the sequence length, so one eigenvalue of A with a positive real part makes it
    /// grow exponentially and a 1024-step training run overflows to NaN. The normal part A_N is trained as a free matrix,
    /// so nothing else keeps it dissipative. When its symmetric part has a positive largest eigenvalue, that eigenvalue is
    /// subtracted from the diagonal, the smallest uniform shift that makes the symmetric part negative semidefinite;
    /// -P^T P only adds damping. Both discretizations then give ||A'|| &lt;= 1. A stable A_N is left exactly as it is.
    /// </remarks>
    internal override void ConstrainParametersAfterOptimizerStep()
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        int h = _modelDimension, n = _stateDimension;
        var symmetric = Engine.TensorMultiplyScalar(
            Engine.TensorAdd(_normalA, Engine.TensorPermute(_normalA, [0, 2, 1])), NumOps.FromDouble(0.5));
        // A Cholesky factor of the negated part proves that no eigenvalue is positive, far cheaper than the eigenvalues.
        var (_, failures) = LinalgDispatch<T>.CholeskyEx(Engine.TensorNegate(symmetric));
        if (Array.TrueForAll(failures.ToArray(), failure => failure == 0)) return;
        var (eigenvalues, _) = LinalgDispatch<T>.Eigh(symmetric);                                 // [H, N]
        var largest = Engine.ReduceMax(eigenvalues, [1], keepDims: true, out _);                  // [H, 1]
        if (!NumOps.GreaterThan(Engine.TensorMaxValue(largest), NumOps.Zero)) return;

        var excess = Engine.Reshape(Engine.TensorMax(largest, NumOps.Zero), [h, 1, 1]);
        Engine.TensorCopy(Engine.TensorSubtract(_normalA, Engine.TensorMultiply(BatchedIdentity(n), excess)), _normalA);
    }

    // Zero-order hold through Van Loan's block exponential: exp(dt [[A, B], [0, 0]]) = [[A', B'], [0, 1]].
    private (Tensor<T> A, Tensor<T> B) DiscretizeZeroOrderHold(Tensor<T> a, Tensor<T> b, Tensor<T> step)
    {
        int h = _modelDimension, n = _stateDimension;
        var top = Engine.TensorConcatenate([a, b], axis: 2);                              // [H, N, N+1]
        var augmented = Engine.TensorConcatenate([top, new Tensor<T>([h, 1, n + 1])], axis: 1);
        var exponential = MatrixExponential(Engine.TensorMultiply(augmented, step));
        var discreteA = Engine.TensorNarrow(Engine.TensorNarrow(exponential, 1, 0, n), 2, 0, n);
        var discreteB = Engine.TensorNarrow(Engine.TensorNarrow(exponential, 1, 0, n), 2, n, 1);
        return (discreteA, discreteB);
    }

    // Batched matrix exponential by scaling and squaring a Taylor series, all through differentiable engine ops.
    private Tensor<T> MatrixExponential(Tensor<T> matrix)
    {
        int m = matrix.Shape[1];
        // The number of squarings is a host decision from the largest 1-norm (max column abs sum) in the batch.
        double norm = NumOps.ToDouble(Engine.TensorMaxValue(Engine.ReduceSum(Engine.TensorAbs(matrix), [1], keepDims: false)));
        int squarings = norm > 0.5 ? (int)Math.Ceiling(Math.Log(norm / 0.5, 2.0)) : 0;
        var scaled = squarings > 0 ? Engine.TensorMultiplyScalar(matrix, NumOps.FromDouble(Math.Pow(2.0, -squarings))) : matrix;

        var identity = Engine.TensorBroadcastTo(Engine.Reshape(Engine.TensorEye<T>(m), [1, m, m]), [matrix.Shape[0], m, m]);
        var result = identity;
        var term = identity;
        for (int k = 1; k <= S4CpuOperations.ExponentialTaylorDegree; k++)
        {
            term = Engine.TensorMultiplyScalar(Engine.BatchMatMul(term, scaled), NumOps.FromDouble(1.0 / k));
            result = Engine.TensorAdd(result, term);
        }

        for (int s = 0; s < squarings; s++) result = Engine.BatchMatMul(result, result);
        return result;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// A plan cannot replay the kernel. The bilinear rule solves a linear system, which runs outside the trace, so the plan
    /// would read an operand that was never computed and train on NaN. The zero-order hold chooses its number of squarings
    /// from the parameters' values on the host. This is temporary: the bilinear rule can compile once a plan can record and
    /// differentiate <c>Linalg.Solve</c>, the zero-order hold once its number of squarings is chosen in a traceable way.
    /// </remarks>
    internal override string? CompiledTrainingGraphBreakReason =>
        "S4Layer discretizes its state space on the host, which a compiled plan cannot replay.";

    /// <inheritdoc/>
    internal override string? CompiledInferenceGraphBreakReason => CompiledTrainingGraphBreakReason;

    /// <inheritdoc/>
    internal override IReadOnlyList<(int Offset, int Length, double MaxLearningRate)>? OwnParameterMaxLearningRates
    {
        get
        {
            if (_stateSpaceMaxLearningRate is not { } cap) return null;
            var capped = new List<(int, int, double)>();
            int offset = 0;
            foreach (var parameter in GetTrainableParameters())
            {
                if (ReferenceEquals(parameter, _normalA) || ReferenceEquals(parameter, _lowRankP)
                    || ReferenceEquals(parameter, _inputMatrix) || ReferenceEquals(parameter, _logStep))
                    capped.Add((offset, parameter.Length, cap));
                offset += parameter.Length;
            }

            return capped;
        }
    }

    /// <inheritdoc/>
    public override void ResetState()
    {
    }

    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        metadata["ModelDimension"] = _modelDimension.ToString();
        metadata["StateDimension"] = _stateDimension.ToString();
        metadata["HippoMethod"] = _hippoMethod.ToString();
        metadata["DiscretizationMethod"] = _discretizationMethod.ToString();
        return metadata;
    }

    // Test access to the parameters, to load reference values.
    internal Tensor<T> NormalA => _normalA;
    internal Tensor<T>? LowRankP => _lowRankP;
    internal Tensor<T> InputMatrix => _inputMatrix;
    internal Tensor<T> OutputMatrix => _outputMatrix;
    internal Tensor<T> Skip => _skip;
    internal Tensor<T> LogStep => _logStep;
    internal Tensor<T> OutputWeights => _outputWeights;
    internal Tensor<T> OutputBias => _outputBias;
}

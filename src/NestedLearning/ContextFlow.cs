using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;

namespace AiDotNet.NestedLearning;

/// <summary>
/// Implementation of Context Flow mechanism for nested learning.
/// Maintains distinct information pathways for each optimization level,
/// enabling deeper computational depth in learning components.
/// </summary>
/// <typeparam name="T">The numeric type</typeparam>
public class ContextFlow<T> : NestedLearningBase<T>, IContextFlow<T>
{
    private readonly int _numLevels;
    private readonly int _contextDimension;
    private readonly Vector<T>[] _contextStates;
    private readonly Matrix<T>[] _transformationMatrices;
    private Matrix<T>[] _compressionMatrices;

    public ContextFlow(int contextDimension, int numLevels = 3)
    {
        _contextDimension = contextDimension;
        _numLevels = numLevels;

        _contextStates = new Vector<T>[numLevels];
        _transformationMatrices = new Matrix<T>[numLevels];
        _compressionMatrices = new Matrix<T>[numLevels];

        InitializeContextFlow();
    }

    private void InitializeContextFlow()
    {
        var random = RandomHelper.CreateSeededRandom(42);

        for (int i = 0; i < _numLevels; i++)
        {
            // Initialize context states to zero
            _contextStates[i] = new Vector<T>(_contextDimension);

            // Initialize transformation matrices with Xavier/Glorot initialization
            _transformationMatrices[i] = new Matrix<T>(_contextDimension, _contextDimension);
            _compressionMatrices[i] = new Matrix<T>(_contextDimension, _contextDimension);

            double scale = Math.Sqrt(2.0 / _contextDimension);
            T scaleFactor = NumOps.FromDouble(scale);

            // Draw both matrices in the original interleaved order, convert once, then scale in T.
            int cells = _contextDimension * _contextDimension;
            var transformationDraws = new double[cells];
            var compressionDraws = new double[cells];
            for (int k = 0; k < cells; k++)
            {
                transformationDraws[k] = (random.NextDouble() - 0.5) * 2.0;
                compressionDraws[k] = (random.NextDouble() - 0.5) * 2.0;
            }

            ConversionsHelper.FromDoubles<T>(transformationDraws, _transformationMatrices[i].AsWritableSpan());
            ConversionsHelper.FromDoubles<T>(compressionDraws, _compressionMatrices[i].AsWritableSpan());
            _transformationMatrices[i] = AiDotNetEngine.Current.MatrixMultiplyScalar(_transformationMatrices[i], scaleFactor);
            _compressionMatrices[i] = AiDotNetEngine.Current.MatrixMultiplyScalar(_compressionMatrices[i], scaleFactor);
        }
    }

    /// <summary>
    /// How much of a level's previous context each step keeps. The rest of the new context, one minus this, comes from
    /// the input. Every propagation path uses this one value, so they cannot drift apart.
    /// </summary>
    private const double ContextDecay = 0.9;

    /// <summary>
    /// <see cref="PropagateContext"/> for every row of <c>[rows, contextDimension]</c>, as operations on the gradient tape.
    /// </summary>
    /// <param name="rows">One input per row; the rows are independent of each other.</param>
    /// <param name="level">The context level.</param>
    /// <param name="carryState">
    /// Whether a single row reads and advances the level's context state. Otherwise every row starts from an empty context.
    /// </param>
    internal Tensor<T> PropagateRows(Tensor<T> rows, int level, bool carryState)
    {
        if (carryState && rows.Shape[0] == 1)
        {
            // The state a call leaves behind is a value, not part of the next call's gradient.
            var previous = Tensor<T>.FromVector(_contextStates[level]).Reshape([1, _contextDimension]);
            var next = Engine.TensorAdd(
                Engine.TensorMultiplyScalar(previous, NumOps.FromDouble(ContextDecay)),
                Transform(rows, level));
            _contextStates[level] = next.ToVector();
            return next;
        }

        return Transform(rows, level);
    }

    /// <summary>The part of the new context that comes from the input: a tenth of each row through the level's matrix.</summary>
    private Tensor<T> Transform(Tensor<T> rows, int level)
    {
        var transposed = Engine.TensorTranspose(Tensor<T>.FromMatrix(_transformationMatrices[level]));
        return Engine.TensorMultiplyScalar(
            Engine.TensorMatMul(rows, transposed), NumOps.Subtract(NumOps.One, NumOps.FromDouble(ContextDecay)));
    }

    /// <inheritdoc />
    public Vector<T> PropagateContext(Vector<T> input, int currentLevel)
    {
        if (input is null)
            throw new ArgumentNullException(nameof(input));
        if (currentLevel < 0 || currentLevel >= _numLevels)
            throw new ArgumentException($"Invalid level: {currentLevel}");
        if (input.Length != _contextDimension)
            throw new ArgumentException(
                $"Expected input length {_contextDimension}, got {input.Length}.",
                nameof(input));

        // Transform input through level-specific transformation. Hand-rolled
        // matrix-vector product (instead of Matrix<T>.Multiply) so the
        // accumulation order is bit-deterministic regardless of memory
        // alignment of the underlying matrix storage. The library's optimized
        // Matrix<T>.Multiply uses SIMD that can produce alignment-dependent
        // rounding (~1e-7 drift) when called on freshly-allocated matrices in
        // a serialize/deserialize round-trip — same numeric data, different
        // SIMD reduction order. HopeNetwork's Clone_ShouldProduceIdenticalOutput
        // requires bit-exact reproducibility so that two networks with
        // identical parameters yield identical predictions.
        var matrix = _transformationMatrices[currentLevel];
        var engine = AiDotNetEngine.Current;
        var transformed = engine.MatrixVectorMultiply(matrix, input);

        // Update context state with exponential moving average (momentum-like)
        T momentum = NumOps.FromDouble(ContextDecay);
        T oneMinusMomentum = NumOps.Subtract(NumOps.One, momentum);

        var currentContext = _contextStates[currentLevel];
        var newContext = engine.Add(engine.Multiply(currentContext, momentum), engine.Multiply(transformed, oneMinusMomentum));

        _contextStates[currentLevel] = newContext;
        return newContext;
    }

    /// <inheritdoc />
    public Vector<T> ComputeContextGradients(Vector<T> upstreamGradient, int level)
    {
        if (level < 0 || level >= _numLevels)
            throw new ArgumentException($"Invalid level: {level}");

        // Backpropagate through transformation matrix
        var transposed = _transformationMatrices[level].Transpose();
        return transposed.Multiply(upstreamGradient);
    }

    /// <inheritdoc />
    public void UpdateFlow(Vector<T>[] gradients, T[] learningRates)
    {
        if (gradients.Length != _numLevels)
            throw new ArgumentException("Number of gradients must match number of levels");

        if (learningRates.Length != _numLevels)
            throw new ArgumentException("Number of learning rates must match number of levels");

        for (int i = 0; i < _numLevels; i++)
        {
            var contextVector = _contextStates[i];
            var gradVector = gradients[i];

            // Compute gradient for transformation matrix using outer product
            // Outer product of grad and context, as a [D,1] x [1,D] matmul.
            var gradColumn = Tensor<T>.FromVector(gradVector).Reshape([_contextDimension, 1]);
            var contextRow = Tensor<T>.FromVector(contextVector).Reshape([1, _contextDimension]);
            var matrixGrad = AiDotNetEngine.Current.TensorMatMul(gradColumn, contextRow).ToMatrix();

            // Update transformation matrix with gradient descent
            var scaled = matrixGrad.Multiply(learningRates[i]);
            _transformationMatrices[i] = _transformationMatrices[i].Subtract(scaled);
        }
    }

    /// <inheritdoc />
    public Vector<T> GetContextState(int level)
    {
        if (level < 0 || level >= _numLevels)
            throw new ArgumentException($"Invalid level: {level}");

        return _contextStates[level];
    }

    /// <inheritdoc />
    public Vector<T> CompressContext(Vector<T> context, int targetLevel)
    {
        if (targetLevel < 0 || targetLevel >= _numLevels)
            throw new ArgumentException($"Invalid target level: {targetLevel}");

        // Compress internal context flows as described in research
        // This enables deeper computational depth
        return _compressionMatrices[targetLevel].Multiply(context);
    }

    /// <inheritdoc />
    public void Reset()
    {
        for (int i = 0; i < _numLevels; i++)
        {
            _contextStates[i] = new Vector<T>(_contextDimension);
        }
    }

    /// <inheritdoc />
    public int NumberOfLevels => _numLevels;

    /// <summary>
    /// Gets the transformation matrices for inspection/debugging.
    /// </summary>
    public Matrix<T>[] GetTransformationMatrices() => _transformationMatrices;

    /// <summary>
    /// Gets the compression matrices for inspection/debugging.
    /// </summary>
    public Matrix<T>[] GetCompressionMatrices() => _compressionMatrices;
}

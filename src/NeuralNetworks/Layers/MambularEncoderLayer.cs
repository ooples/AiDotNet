using System.Collections.Generic;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers.SSM;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// The Mamba stack of Mambular: every block adds <c>Mamba(RMSNorm(x))</c> to its input, scanning the columns of a row as a
/// sequence.
/// </summary>
/// <remarks>
/// <para>
/// With <c>bidirectional</c> the same blocks also read the columns from last to first, as
/// <see cref="Tabular.MambularBase{T}"/> does. Both readings of a column are put side by side, so a token leaves twice as wide.
/// </para>
/// <para><b>For Beginners:</b> A Mamba block reads the columns one after the other and remembers what it saw. Reading them in
/// both directions lets every column take the columns after it into account too.</para>
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class MambularEncoderLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _tokenCount;
    private readonly int _embeddingDimension;
    private readonly int _numLayers;
    private readonly int _stateDimension;
    private readonly int _expandFactor;
    private readonly int _convKernelSize;
    private readonly double _deltaMin;
    private readonly double _deltaMax;
    private readonly bool _bidirectional;

    private readonly RMSNormalizationLayer<T>[] _norms;
    private readonly MambaBlock<T>[] _blocks;

    /// <summary>Creates the stack.</summary>
    /// <param name="tokenCount">The number of tokens per row, one per column.</param>
    /// <param name="embeddingDimension">The width of a token.</param>
    /// <param name="numLayers">The number of Mamba blocks.</param>
    /// <param name="stateDimension">The state size of the selective scan.</param>
    /// <param name="expandFactor">How many times wider a block works than a token.</param>
    /// <param name="convKernelSize">The kernel size of a block's convolution.</param>
    /// <param name="deltaMin">The smallest initial step size of the scan.</param>
    /// <param name="deltaMax">The largest initial step size of the scan.</param>
    /// <param name="bidirectional">Whether the columns are also read from last to first.</param>
    public MambularEncoderLayer(
        [LayerState] int tokenCount,
        [LayerState] int embeddingDimension,
        [LayerState] int numLayers,
        [LayerState] int stateDimension,
        [LayerState] int expandFactor,
        [LayerState] int convKernelSize,
        [LayerState] double deltaMin,
        [LayerState] double deltaMax,
        [LayerState] bool bidirectional)
        : base([tokenCount, embeddingDimension], [tokenCount, bidirectional ? 2 * embeddingDimension : embeddingDimension])
    {
        if (tokenCount <= 0) throw new ArgumentOutOfRangeException(nameof(tokenCount));
        if (embeddingDimension <= 0) throw new ArgumentOutOfRangeException(nameof(embeddingDimension));
        if (numLayers <= 0) throw new ArgumentOutOfRangeException(nameof(numLayers));
        _tokenCount = tokenCount;
        _embeddingDimension = embeddingDimension;
        _numLayers = numLayers;
        _stateDimension = stateDimension;
        _expandFactor = expandFactor;
        _convKernelSize = convKernelSize;
        _deltaMin = deltaMin;
        _deltaMax = deltaMax;
        _bidirectional = bidirectional;

        _norms = new RMSNormalizationLayer<T>[numLayers];
        _blocks = new MambaBlock<T>[numLayers];
        for (int i = 0; i < numLayers; i++)
        {
            _norms[i] = new RMSNormalizationLayer<T>(embeddingDimension);
            _blocks[i] = new MambaBlock<T>(tokenCount, embeddingDimension, stateDimension, expandFactor, convKernelSize,
                deltaMin: deltaMin, deltaMax: deltaMax);
            // The block would add its normalized input; this layer adds the input itself.
            ((ISelfResidualLayer)_blocks[i]).AppliesOwnResidual = false;
            RegisterSubLayer(_norms[i]);
            RegisterSubLayer(_blocks[i]);
        }
    }

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    /// <inheritdoc/>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 3
            ? null
            :
            [
                new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
                new(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)),
                new(TensorAxis.Features, AxisRelation.Fixed(_bidirectional ? 2 * _embeddingDimension : _embeddingDimension)),
            ];

    /// <inheritdoc/>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 3 || input.Shape[1] != _tokenCount || input.Shape[2] != _embeddingDimension)
            throw new ArgumentException(
                $"Expected [rows, {_tokenCount}, {_embeddingDimension}]; got [{string.Join(", ", input.Shape.ToArray())}].", nameof(input));
        var ahead = Scan(input);
        if (!_bidirectional) return ahead;

        var columns = new[] { 1 };
        var behind = Engine.TensorFlip(Scan(Engine.TensorFlip(input, columns)), columns);
        return Engine.TensorConcatenate(new[] { ahead, behind }, 2);
    }

    private Tensor<T> Scan(Tensor<T> tokens)
    {
        for (int i = 0; i < _blocks.Length; i++)
            tokens = Engine.TensorAdd(tokens, _blocks[i].Forward(_norms[i].Forward(tokens)));
        return tokens;
    }

    /// <inheritdoc/>
    public override void ResetState()
    {
        foreach (var child in GetSubLayers()) child.ResetState();
    }
}

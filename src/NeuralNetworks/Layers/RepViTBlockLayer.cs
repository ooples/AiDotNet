using AiDotNet.Attributes;
using AiDotNet.Interfaces;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Implements the token mixer and channel mixer from a RepViT block.
/// </summary>
/// <typeparam name="T">The numeric type used by tensors and trainable parameters.</typeparam>
/// <remarks>
/// <para>
/// The training graph follows the authors' reference implementation: a re-parameterizable
/// depthwise token mixer, optional squeeze-and-excitation, then a residual two-layer pointwise
/// channel mixer with GELU. Re-parameterization is an inference optimization and does not change
/// the training graph represented here.
/// </para>
/// <para><b>For Beginners:</b> This layer first mixes nearby image pixels and then mixes feature
/// channels. The residual path preserves the input features while the new transformations learn.
/// </para>
/// <para><b>Reference:</b> Ao Wang et al., <i>RepViT: Revisiting Mobile CNN From ViT Perspective</i>,
/// 2023, <see href="https://arxiv.org/abs/2307.09283">arXiv:2307.09283</see>.</para>
/// </remarks>
[LayerCategory(LayerCategory.Convolution)]
[LayerCategory(LayerCategory.Residual)]
[LayerTask(LayerTask.FeatureExtraction)]
[LayerTask(LayerTask.SpatialProcessing)]
[LayerProperty(IsTrainable = true, ChangesShape = true, ExpectedInputRank = 4,
    Cost = ComputeCost.Medium, TestInputShape = "1, 4, 8, 8", TestConstructorArgs = "4, 4")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    BatchOptional = true, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    BatchOptional = true, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public sealed partial class RepViTBlockLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _inChannels;
    private readonly int _outChannels;
    private readonly int _stride;
    private readonly bool _useSE;
    private readonly RepViTTokenMixerForm _form;

    private readonly ConvolutionalLayer<T> _tokenDepthwise;
    private readonly BatchNormalizationLayer<T> _tokenDepthwiseBn;
    private readonly ConvolutionalLayer<T>? _tokenReparamPointwise;
    private readonly BatchNormalizationLayer<T>? _tokenReparamBn;
    private readonly ConvolutionalLayer<T>? _tokenProjection;
    private readonly BatchNormalizationLayer<T>? _tokenProjectionBn;
    private readonly SqueezeAndExcitationLayer<T>? _se;
    private readonly ConvolutionalLayer<T>? _seReduce;
    private readonly ConvolutionalLayer<T>? _seExpand;
    private readonly bool _keepsResolution;
    private readonly int _spatialStride;
    private readonly ConvolutionalLayer<T> _channelExpand;
    private readonly BatchNormalizationLayer<T> _channelExpandBn;
    private readonly ConvolutionalLayer<T> _channelProject;
    private readonly BatchNormalizationLayer<T> _channelProjectBn;

    /// <summary>Creates one RepViT block for known input and output channel widths.</summary>
    public RepViTBlockLayer(int inChannels, int outChannels, int stride = 1, bool useSE = false)
        : this(inChannels, outChannels, stride, useSE, RepViTTokenMixerForm.OuterNorm)
    {
    }

    /// <summary>Creates one RepViT block whose stride-1 token mixer has the given form.</summary>
    /// <remarks>The construction state lives on this constructor, so the generated factory that rebuilds a block (clone
    /// and deserialization) restores its token-mixer form: an EdgeSAM block stays EdgeSAM's branch-normalized form.
    /// <paramref name="keepsResolution"/> builds a stride-2 (downsampling) block whose depthwise convolution runs at
    /// stride 1, as RepViT-SAM's code builds the block that enters its last stage (<c>stride if inp != 320 else 1</c>), so
    /// the encoder ends at stride 16.</remarks>
    internal RepViTBlockLayer(
        [LayerState] int inChannels,
        [LayerState] int outChannels,
        [LayerState] int stride,
        [LayerState] bool useSE,
        [LayerState(Key = "TokenMixerForm")] RepViTTokenMixerForm form,
        [LayerState(Key = "KeepsResolution")] bool keepsResolution = false)
        : base([inChannels, -1, -1], [outChannels, -1, -1])
    {
        if (inChannels <= 0) throw new ArgumentOutOfRangeException(nameof(inChannels));
        if (outChannels <= 0) throw new ArgumentOutOfRangeException(nameof(outChannels));
        if (stride is not (1 or 2))
            throw new ArgumentOutOfRangeException(nameof(stride), stride, "RepViT stride must be 1 or 2.");
        if (stride == 1 && inChannels != outChannels)
            throw new ArgumentException("A stride-1 RepViT block requires matching input and output channels.");

        if (keepsResolution && stride != 2)
            throw new ArgumentException("Only a downsampling (stride-2) RepViT block can keep its input resolution.", nameof(keepsResolution));

        _inChannels = inChannels;
        _outChannels = outChannels;
        _stride = stride;
        _useSE = useSE;
        _form = form;
        _keepsResolution = keepsResolution;
        _spatialStride = keepsResolution ? 1 : stride;

        var identity = (IActivationFunction<T>)new IdentityActivation<T>();
        // EdgeSAM's and RepViT-SAM's Conv2d_BN convolutions have no bias (the BatchNorm after each supplies the shift).
        var normed = form is RepViTTokenMixerForm.BranchNorm or RepViTTokenMixerForm.OuterNormBiasFree
            ? Enums.BiasMode.Never : Enums.BiasMode.Auto;
        _tokenDepthwise = new ConvolutionalLayer<T>(
            inChannels, 3, _spatialStride, 1, identity, groups: inChannels, biasMode: normed);
        _tokenDepthwiseBn = CreateChannelsFirstBatchNorm(inChannels);

        if (stride == 1)
        {
            // RepVGGDW training form: Conv3x3-BN + Conv1x1 + identity, followed by BN (RepViT); or
            // Conv3x3-BN + Conv1x1-BN + identity with no outer BN (the earlier form EdgeSAM keeps).
            _tokenReparamPointwise = new ConvolutionalLayer<T>(
                inChannels, 1, 1, 0, identity, groups: inChannels,
                biasMode: form == RepViTTokenMixerForm.BranchNorm ? Enums.BiasMode.Never : Enums.BiasMode.Auto);
            _tokenReparamBn = CreateChannelsFirstBatchNorm(inChannels);
        }
        else
        {
            // Downsampling token mixer projects channels only after its depthwise spatial step.
            _tokenProjection = new ConvolutionalLayer<T>(outChannels, 1, 1, 0, identity, biasMode: normed);
            _tokenProjectionBn = CreateChannelsFirstBatchNorm(outChannels);
        }

        if (useSE && form == RepViTTokenMixerForm.OuterNormBiasFree)
        {
            // timm's SqueezeExcite(inp, 0.25): two 1x1 convolutions with bias around a ReLU, at the reduced width
            // make_divisible(0.25 * inp, 8) (24 for 80 channels, which does not divide 80).
            _seReduce = new ConvolutionalLayer<T>(SEReducedChannels(inChannels), 1, 1, 0, identity);
            _seExpand = new ConvolutionalLayer<T>(inChannels, 1, 1, 0, identity);
        }
        else
        {
            _se = useSE
                ? new SqueezeAndExcitationLayer<T>(
                    inChannels, GetSEReductionRatio(inChannels), firstActivation: (IActivationFunction<T>?)null)
                : null;
        }

        _channelExpand = new ConvolutionalLayer<T>(outChannels * 2, 1, 1, 0, identity, biasMode: normed);
        _channelExpandBn = CreateChannelsFirstBatchNorm(outChannels * 2);
        _channelProject = new ConvolutionalLayer<T>(outChannels, 1, 1, 0, identity, biasMode: normed);
        _channelProjectBn = CreateChannelsFirstBatchNorm(outChannels);

        // The reference initializes the final channel-mixer BN scale to zero, making this
        // residual branch an exact identity at construction while preserving every other BN state.
        _channelProjectBn.ZeroInitGamma();

        foreach (var layer in EnumerateAllLayers()) RegisterSubLayer(layer);
    }

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        var channels = new OutputAxisContract(TensorAxis.Channels, AxisRelation.Fixed(_outChannels));
        var height = new OutputAxisContract(
            TensorAxis.Height,
            AxisRelation.Window(TensorAxis.Height, kernel: 3, stride: _spatialStride, padding: 1));
        var width = new OutputAxisContract(
            TensorAxis.Width,
            AxisRelation.Window(TensorAxis.Width, kernel: 3, stride: _spatialStride, padding: 1));

        return inputRank switch
        {
            3 => [channels, height, width],
            4 =>
            [
                new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
                channels,
                height,
                width
            ],
            _ => null
        };
    }

    /// <inheritdoc />
    protected override void OnFirstForward(Tensor<T> input)
    {
        int channelAxis;
        int heightAxis;
        int widthAxis;
        if (input.Rank == 3)
        {
            channelAxis = 0;
            heightAxis = 1;
            widthAxis = 2;
        }
        else if (input.Rank == 4)
        {
            channelAxis = 1;
            heightAxis = 2;
            widthAxis = 3;
        }
        else
        {
            throw new ArgumentException(
                $"RepViT block requires rank-3 [C,H,W] or rank-4 [B,C,H,W] input; got rank {input.Rank}.",
                nameof(input));
        }

        if (input.Shape[channelAxis] != _inChannels)
        {
            throw new ArgumentException(
                $"RepViT block expected {_inChannels} input channels, got {input.Shape[channelAxis]}.",
                nameof(input));
        }

        int inputHeight = input.Shape[heightAxis];
        int inputWidth = input.Shape[widthAxis];
        int outputHeight = (inputHeight - 1) / _spatialStride + 1;
        int outputWidth = (inputWidth - 1) / _spatialStride + 1;
        ResolveShapes(
            [_inChannels, inputHeight, inputWidth],
            [_outChannels, outputHeight, outputWidth]);
    }

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        bool unbatched = input.Rank == 3;
        var x = unbatched
            ? Engine.Reshape(input, [1, input.Shape[0], input.Shape[1], input.Shape[2]])
            : input;
        if (x.Rank != 4 || x.Shape[1] != _inChannels)
            throw new ArgumentException($"RepViT block expects [B,{_inChannels},H,W].", nameof(input));

        var token = _tokenDepthwiseBn.Forward(_tokenDepthwise.Forward(x));
        if (_stride == 1)
        {
            var pointwise = _tokenReparamPointwise
                ?? throw new InvalidOperationException("Stride-1 token mixer was not initialized.");
            var outputBn = _tokenReparamBn
                ?? throw new InvalidOperationException("Stride-1 token mixer BN was not initialized.");
            token = _form == RepViTTokenMixerForm.BranchNorm
                ? Engine.TensorAdd(Engine.TensorAdd(token, outputBn.Forward(pointwise.Forward(x))), x)
                : outputBn.Forward(Engine.TensorAdd(Engine.TensorAdd(token, pointwise.Forward(x)), x));
            token = ApplySqueezeExcitation(token);
        }
        else
        {
            var projection = _tokenProjection
                ?? throw new InvalidOperationException("Downsampling token projection was not initialized.");
            var projectionBn = _tokenProjectionBn
                ?? throw new InvalidOperationException("Downsampling token projection BN was not initialized.");
            token = ApplySqueezeExcitation(token);
            token = projectionBn.Forward(projection.Forward(token));
        }

        var channel = _channelExpandBn.Forward(_channelExpand.Forward(token));
        // nn.GELU: the exact (erf) GELU, not the tanh approximation.
        channel = AiDotNet.Helpers.ActivationHelper.ExactGelu(channel, Engine);
        channel = _channelProjectBn.Forward(_channelProject.Forward(channel));
        var output = Engine.TensorAdd(token, channel);

        if (!IsShapeResolved)
            ResolveShapes(
                [_inChannels, x.Shape[2], x.Shape[3]],
                [_outChannels, output.Shape[2], output.Shape[3]]);

        return unbatched
            ? Engine.Reshape(output, [output.Shape[1], output.Shape[2], output.Shape[3]])
            : output;
    }

    private Tensor<T> ApplySqueezeExcitation(Tensor<T> input)
    {
        if (_seReduce is not null && _seExpand is not null)
        {
            var pooled = Engine.ReduceMean(input, new[] { 2, 3 }, keepDims: true);
            var gate = Engine.TensorSigmoid(_seExpand.Forward(Engine.ReLU(_seReduce.Forward(pooled))));
            return Engine.TensorMultiply(input, Engine.TensorBroadcastTo(gate, input.Shape.ToArray()));
        }
        if (_se is null) return input;

        var channelsLast = Engine.TensorPermute(input, [0, 2, 3, 1]);
        return Engine.TensorPermute(_se.Forward(channelsLast), [0, 3, 1, 2]);
    }

    /// <inheritdoc />
    public override void UpdateParameters(T learningRate)
    {
        foreach (var layer in EnumerateParameterLayers()) layer.UpdateParameters(learningRate);
    }

    /// <inheritdoc />
    public override void ClearGradients()
    {
        base.ClearGradients();
        foreach (var layer in EnumerateParameterLayers()) layer.ClearGradients();
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        foreach (var layer in EnumerateAllLayers()) layer.ResetState();
    }

    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        metadata["InChannels"] = _inChannels.ToString();
        metadata["OutChannels"] = _outChannels.ToString();
        metadata["Stride"] = _stride.ToString();
        metadata["UseSE"] = _useSE.ToString();
        metadata["TokenMixerForm"] = _form.ToString();
        metadata["KeepsResolution"] = _keepsResolution.ToString();
        return metadata;
    }

    /// <summary>
    /// Loads the official block's tensors below <paramref name="prefix"/>: <c>token_mixer</c> (a stride-2 <c>Conv2d_BN</c>,
    /// squeeze-and-excitation and <c>Conv2d_BN</c>; or <c>RepVGGDW</c>'s <c>conv</c> and <c>conv1</c>, plus its <c>bn</c> in
    /// RepViT's form, then squeeze-and-excitation) and <c>channel_mixer.m</c> (two <c>Conv2d_BN</c>s around the GELU).
    /// The layer must have run once so every convolution knows its input width.
    /// </summary>
    internal void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source, string prefix)
    {
        void ConvBn(ConvolutionalLayer<T> conv, BatchNormalizationLayer<T> bn, string name, int inputsPerGroup, int kernel)
        {
            // The official convolution has no bias; a convolution here that keeps one gets a zero bias.
            conv.MaterializeParameters();
            var filters = conv.GetFilters();
            source.CopyTo($"{name}.c.weight", new[] { conv.OutputDepth, inputsPerGroup, kernel, kernel }, filters);
            Engine.InvalidatePersistentTensor(filters);
            if (conv.GetBiases() is { } biases)
            {
                biases.AsWritableSpan().Clear();
                biases.IncrementVersion();
                Engine.InvalidatePersistentTensor(biases);
            }
            AiDotNet.TextToSpeech.CodecBased.TorchParameters.BatchNorm(bn, source, $"{name}.bn.", conv.OutputDepth);
        }
        void Squeeze(string name)
        {
            if (_seReduce is not null && _seExpand is not null)
            {
                int width = _seReduce.OutputDepth;
                AiDotNet.TextToSpeech.CodecBased.TorchParameters.Conv2d(_seReduce, source, $"{name}.fc1.weight",
                    new[] { width, _inChannels, 1, 1 }, $"{name}.fc1.bias");
                AiDotNet.TextToSpeech.CodecBased.TorchParameters.Conv2d(_seExpand, source, $"{name}.fc2.weight",
                    new[] { _inChannels, width, 1, 1 }, $"{name}.fc2.bias");
                return;
            }
            if (_se is null) return;
            var tensors = _se.GetTrainableParameters();
            int reduced = tensors[1].Length;
            source.CopyTransposedTo($"{name}.fc1.weight", new[] { reduced, _inChannels, 1, 1 }, reduced, _inChannels, tensors[0]);
            source.CopyTo($"{name}.fc1.bias", new[] { reduced }, tensors[1]);
            source.CopyTransposedTo($"{name}.fc2.weight", new[] { _inChannels, reduced, 1, 1 }, _inChannels, reduced, tensors[2]);
            source.CopyTo($"{name}.fc2.bias", new[] { _inChannels }, tensors[3]);
            foreach (var t in tensors) Engine.InvalidatePersistentTensor(t);
        }
        string token = $"{prefix}.token_mixer";
        if (_stride == 1)
        {
            var pointwise = _tokenReparamPointwise ?? throw new InvalidOperationException("Stride-1 token mixer was not initialized.");
            var bn = _tokenReparamBn ?? throw new InvalidOperationException("Stride-1 token mixer BN was not initialized.");
            ConvBn(_tokenDepthwise, _tokenDepthwiseBn, $"{token}.0.conv", 1, 3);
            if (_form == RepViTTokenMixerForm.BranchNorm)
            {
                ConvBn(pointwise, bn, $"{token}.0.conv1", 1, 1);
            }
            else
            {
                AiDotNet.TextToSpeech.CodecBased.TorchParameters.Conv2d(pointwise, source, $"{token}.0.conv1.weight",
                    new[] { _inChannels, 1, 1, 1 }, $"{token}.0.conv1.bias");
                AiDotNet.TextToSpeech.CodecBased.TorchParameters.BatchNorm(bn, source, $"{token}.0.bn.", _inChannels);
            }
            Squeeze($"{token}.1");
        }
        else
        {
            var projection = _tokenProjection ?? throw new InvalidOperationException("Downsampling token projection was not initialized.");
            var projectionBn = _tokenProjectionBn ?? throw new InvalidOperationException("Downsampling token projection BN was not initialized.");
            ConvBn(_tokenDepthwise, _tokenDepthwiseBn, $"{token}.0", 1, 3);
            Squeeze($"{token}.1");
            ConvBn(projection, projectionBn, $"{token}.2", _inChannels, 1);
        }
        ConvBn(_channelExpand, _channelExpandBn, $"{prefix}.channel_mixer.m.0", _outChannels, 1);
        ConvBn(_channelProject, _channelProjectBn, $"{prefix}.channel_mixer.m.2", 2 * _outChannels, 1);
    }

    private static BatchNormalizationLayer<T> CreateChannelsFirstBatchNorm(int channels)
    {
        return new BatchNormalizationLayer<T>(channels)
        {
            Layout = BatchNormDataLayout.ChannelsFirst
        };
    }

    /// <summary>timm's <c>make_divisible(0.25 * channels, 8)</c>, the reduced width of RepViT's squeeze-and-excitation.</summary>
    internal static int SEReducedChannels(int channels)
    {
        int reducedChannels = Math.Max(8, (int)(channels * 0.25 + 4) / 8 * 8);
        if (reducedChannels < 0.9 * channels * 0.25) reducedChannels += 8;
        return reducedChannels;
    }

    private static int GetSEReductionRatio(int channels)
    {
        // timm's SqueezeExcite rounds rd_ratio=0.25 to a multiple of eight. RepViT-M0.9's
        // 48-channel stage therefore uses 16 reduced channels (ratio 3), not 12 (ratio 4).
        int reducedChannels = Math.Max(8, (int)(channels * 0.25 + 4) / 8 * 8);
        if (reducedChannels < 0.9 * channels * 0.25) reducedChannels += 8;
        if (channels % reducedChannels != 0)
            throw new ArgumentException("RepViT SE width must divide the block channel width.", nameof(channels));
        return channels / reducedChannels;
    }

    private IEnumerable<LayerBase<T>> EnumerateParameterLayers()
    {
        yield return _tokenDepthwise;
        yield return _tokenDepthwiseBn;
        if (_tokenReparamPointwise is not null) yield return _tokenReparamPointwise;
        if (_tokenReparamBn is not null) yield return _tokenReparamBn;
        if (_tokenProjection is not null) yield return _tokenProjection;
        if (_tokenProjectionBn is not null) yield return _tokenProjectionBn;
        if (_se is not null) yield return _se;
        if (_seReduce is not null) yield return _seReduce;
        if (_seExpand is not null) yield return _seExpand;
        yield return _channelExpand;
        yield return _channelExpandBn;
        yield return _channelProject;
        yield return _channelProjectBn;
    }

    private IEnumerable<LayerBase<T>> EnumerateAllLayers()
    {
        foreach (var layer in EnumerateParameterLayers()) yield return layer;
    }

    private static Vector<T> Concatenate(IEnumerable<LayerBase<T>> layers, bool gradients)
    {
        var parts = new List<Vector<T>>();
        foreach (var layer in layers)
        {
            parts.Add(gradients ? layer.GetParameterGradients() : layer.GetParameters());
        }
        return Vector<T>.Concatenate(parts);
    }
}

/// <summary>The form of a stride-1 RepViT token mixer (the training-time <c>RepVGGDW</c>).</summary>
internal enum RepViTTokenMixerForm
{
    /// <summary>RepViT's form: <c>BN(Conv3x3-BN(x) + Conv1x1(x) + x)</c>, the 1×1 branch with a bias.</summary>
    OuterNorm,

    /// <summary>The earlier form EdgeSAM keeps: <c>Conv3x3-BN(x) + Conv1x1-BN(x) + x</c>, with no outer BN.</summary>
    BranchNorm,

    /// <summary>
    /// RepViT's form as RepViT-SAM's code builds it (THU-MIG/RepViT <c>sam/repvit_sam/modeling/repvit.py</c>):
    /// <c>BN(Conv3x3-BN(x) + Conv1x1(x) + x)</c> with every <c>Conv2d_BN</c> convolution bias-free (only the 1×1 branch has
    /// a bias), and timm's squeeze-and-excitation (two 1×1 convolutions with bias) at the rounded width
    /// <c>make_divisible(0.25·C, 8)</c>.
    /// </summary>
    OuterNormBiasFree,
}

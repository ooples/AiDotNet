using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Diffusion.Control;

/// <summary>
/// A ControlNet for a multimodal diffusion transformer (SD3's MMDiT, FLUX's double/single-stream DiT), as diffusers'
/// <c>SD3ControlNetModel</c> and <c>FluxControlNetModel</c> build it: a trainable copy of the transformer's
/// embeddings and first blocks, a zero-initialized patch embedding for the control latent, and a zero-initialized
/// linear layer after every copied block whose output is added to the base transformer's image tokens.
/// </summary>
/// <remarks>
/// <para>
/// The control image is encoded by the model's VAE and patchified like the noisy latent; its embedding is added to the
/// copy's image tokens after the position embedding. Each copied block's image tokens pass through a zero-initialized
/// linear layer, giving one residual per block; the base transformer adds residual <c>i / ceil(blocks / residuals)</c>
/// to the image tokens after its block <c>i</c>, for its joint blocks and its single-stream blocks separately. With the
/// zero initialization (the transformer analogue of ControlNet's zero convolutions, Zhang et al. 2023) a fresh
/// ControlNet leaves the base prediction unchanged.
/// </para>
/// <para>
/// The copy starts from the base transformer's weights (<c>from_transformer</c>), taken on first use like
/// <see cref="ControlNetBranch{T}"/>; weights set before then win.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
internal sealed class TransformerControlNetBranch<T> : ControlLayerSet<T>
{
    private readonly MMDiTNoisePredictor<T> _predictor;
    private readonly MMDiTNoisePredictor<T>.ControlNetCopy _copy;
    private readonly DenseLayer<T> _controlEmbed;
    private readonly List<DenseLayer<T>> _jointProjections;
    private readonly List<DenseLayer<T>> _singleProjections;
    private bool _initialized;

    /// <summary>
    /// Builds a ControlNet copying the first <paramref name="numJointLayers"/> joint and
    /// <paramref name="numSingleLayers"/> single-stream blocks of <paramref name="predictor"/>.
    /// </summary>
    internal TransformerControlNetBranch(MMDiTNoisePredictor<T> predictor, int numJointLayers, int numSingleLayers)
    {
        _predictor = predictor ?? throw new ArgumentNullException(nameof(predictor));
        _copy = predictor.CreateControlNetCopy(numJointLayers, numSingleLayers);
        _controlEmbed = ControlResiduals.ZeroLinear<T>(predictor.PatchDimension, predictor.HiddenSize);
        _jointProjections = new List<DenseLayer<T>>(numJointLayers);
        for (int i = 0; i < numJointLayers; i++)
            _jointProjections.Add(ControlResiduals.ZeroLinear<T>(predictor.HiddenSize, predictor.HiddenSize));
        _singleProjections = new List<DenseLayer<T>>(numSingleLayers);
        for (int i = 0; i < numSingleLayers; i++)
            _singleProjections.Add(ControlResiduals.ZeroLinear<T>(predictor.HiddenSize, predictor.HiddenSize));
    }

    /// <summary>
    /// The number of blocks a ControlNet copies from a base of <paramref name="baseBlocks"/>, one in
    /// <paramref name="ratio"/> (at least one when the base has any).
    /// </summary>
    internal static int CopiedBlocks(int baseBlocks, int ratio) => baseBlocks <= 0 ? 0 : (baseBlocks + ratio - 1) / ratio;

    /// <summary>The zero-initialized patch embedding of the control latent.</summary>
    internal DenseLayer<T> ControlInputEmbedding => _controlEmbed;

    /// <summary>The zero-initialized output projections: the joint blocks', then the single-stream blocks'.</summary>
    internal IReadOnlyList<DenseLayer<T>> ZeroProjections => _jointProjections.Concat(_singleProjections).ToList();

    /// <summary>Whether the copy holds its starting weights: copied from the base, or set from outside.</summary>
    internal bool IsInitialized
    {
        get => _initialized;
        set => _initialized = value;
    }

    /// <summary>Each layer of the base the copy starts from, with the copy's layer.</summary>
    internal IReadOnlyList<(ILayer<T> Source, ILayer<T> Copy)> CopiedLayers() => _predictor.PairControlNetCopyLayers(_copy);

    /// <inheritdoc />
    protected override void EnsureReady()
    {
        if (_initialized || LayerBase<T>.IsInferringShapes) return;
        ControlResiduals.CopyLayers(CopiedLayers());
        _initialized = true;
    }

    /// <inheritdoc />
    protected override void OnParametersSet() => _initialized = true;

    /// <inheritdoc />
    protected override IEnumerable<ILayer<T>> Layers()
    {
        foreach (var layer in _copy.Layers()) yield return layer;
        yield return _controlEmbed;
        foreach (var layer in _jointProjections) yield return layer;
        foreach (var layer in _singleProjections) yield return layer;
    }

    /// <summary>
    /// Runs the copy with the control latent and returns the zero-projected residuals for the base's joint and
    /// single-stream blocks.
    /// </summary>
    internal (List<Tensor<T>> Joint, List<Tensor<T>> Single) ComputeResiduals(
        MMDiTNoisePredictor<T> predictor, Tensor<T> noisyLatent, int timestep, Tensor<T>? conditioning, Tensor<T> controlLatent)
    {
        if (!ReferenceEquals(predictor, _predictor))
            throw new ArgumentException("The ControlNet was built for a different transformer.", nameof(predictor));
        EnsureReady();
        var (joint, single) = _predictor.ForwardControlNetCopy(
            _copy, _controlEmbed, noisyLatent, timestep, conditioning, controlLatent);

        var jointResiduals = new List<Tensor<T>>(joint.Count);
        for (int i = 0; i < joint.Count; i++) jointResiduals.Add(ControlResiduals.PerToken(_jointProjections[i], joint[i]));
        var singleResiduals = new List<Tensor<T>>(single.Count);
        for (int i = 0; i < single.Count; i++) singleResiduals.Add(ControlResiduals.PerToken(_singleProjections[i], single[i]));
        return (jointResiduals, singleResiduals);
    }

    /// <summary>Predicts noise with this ControlNet's residuals, scaled by <paramref name="strength"/>.</summary>
    internal Tensor<T> PredictNoise(
        MMDiTNoisePredictor<T> predictor, Tensor<T> noisyLatent, int timestep, Tensor<T>? conditioning,
        Tensor<T> controlLatent, double strength)
    {
        var (joint, single) = ComputeResiduals(predictor, noisyLatent, timestep, conditioning, controlLatent);
        return predictor.PredictNoiseWithControlResiduals(
            noisyLatent, timestep, conditioning,
            ControlResiduals.Scale(joint, strength), ControlResiduals.Scale(single, strength));
    }
}

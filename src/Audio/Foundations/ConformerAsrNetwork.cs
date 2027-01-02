using AiDotNet.ActivationFunctions;
using AiDotNet.Diffusion.Audio;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Audio.Foundations;

/// <summary>The decoder a <see cref="ConformerAsrNetwork{T}"/> trains and decodes with.</summary>
internal enum ConformerAsrDecoder
{
    /// <summary>A linear CTC layer on the encoder (Graves et al. 2006).</summary>
    Ctc,

    /// <summary>An RNN transducer: an LSTM prediction network and a joint network (Graves 2012).</summary>
    Transducer,

    /// <summary>A token-and-duration transducer (Xu et al. 2023): the joint network also predicts how many frames each
    /// emission advances.</summary>
    TokenAndDuration,

    /// <summary>An attention decoder alone, without a CTC layer.</summary>
    Attention,

    /// <summary>No decoder: the encoder alone, whose output another network reads (an LLM through an adapter).</summary>
    None,
}

/// <summary>The activation of a feed-forward network.</summary>
internal enum ConformerAsrFeedForward
{
    /// <summary>Linear, ReLU, linear.</summary>
    Relu,

    /// <summary>Linear, GELU, linear.</summary>
    Gelu,

    /// <summary>A SwiGLU gate (Shazeer 2020): one linear layer to twice the units, Swish of one half times the other,
    /// then a linear layer back.</summary>
    SwiGlu,
}

/// <summary>How a <see cref="ConformerAsrNetwork{T}"/> normalizes its log-mel features.</summary>
internal enum ConformerAsrFeatureNormalization
{
    /// <summary>Each bin to zero mean and unit variance over the utterance (NeMo's <c>normalize: per_feature</c>).</summary>
    PerFeature,

    /// <summary>The log-mel features as they are (NeMo's <c>normalize: NA</c>, which streaming models use because a
    /// statistic over the whole utterance is not available in a stream).</summary>
    None,
}

/// <summary>The encoder block a <see cref="ConformerAsrNetwork{T}"/> stacks.</summary>
internal enum ConformerAsrBlock
{
    /// <summary>Conformer (Gulati et al. 2020): macaron feed-forward modules around self-attention and a convolution
    /// module.</summary>
    Conformer,

    /// <summary>Branchformer (Peng et al. 2022): self-attention and a convolutional gating MLP in parallel branches,
    /// concatenated and projected.</summary>
    Branchformer,

    /// <summary>E-Branchformer (Kim et al. 2022): Branchformer's branches merged through a depthwise convolution, between
    /// macaron feed-forward modules.</summary>
    EBranchformer,

    /// <summary>A pre-norm Transformer encoder layer (ESPnet's): self-attention and a ReLU feed-forward network, each with
    /// a residual, after absolute sinusoidal positions are added to the scaled input.</summary>
    Transformer,
}

/// <summary>The convolutional front end that shortens the feature sequence.</summary>
internal enum ConformerAsrSubsampling
{
    /// <summary>Two 3x3 stride-2 convolutions with ReLU: 4x (Gulati et al. 2020, Figure 1).</summary>
    Conv4x,

    /// <summary>Fast Conformer's 8x depthwise-separable striding (Rekesh et al. 2023, section 3.1): a 3x3 stride-2
    /// convolution, then two depthwise 3x3 stride-2 convolutions each followed by a pointwise convolution, all with ReLU
    /// and padding 1.</summary>
    DepthwiseStriding8x,

    /// <summary>The same striding at 4x (NeMo's dw_striding with subsampling_factor 4): the 3x3 stride-2 convolution and
    /// one depthwise-separable stride-2 stage.</summary>
    DepthwiseStriding4x,

    /// <summary>Moonshine's stem over the raw waveform (Jeffries et al. 2024, Figure 3): a width-127 stride-64 convolution
    /// with tanh and group normalization, a width-7 stride-3 convolution with GELU and a width-3 stride-2 convolution with
    /// GELU, 384x in all.</summary>
    RawWaveformStem,

    /// <summary>Mohamed et al. 2019's convolutional context (section 2.2): two 2-D convolution blocks of 64 and 128 channels,
    /// each two 3x3 convolutions with layer norm and ReLU followed by 2x2 max pooling, 4x in time.</summary>
    VggBlocks,
}

/// <summary>A Conformer recognizer's shape: front end, encoder and decoder.</summary>
internal sealed record ConformerAsrConfiguration
{
    public int SampleRate { get; init; } = 16000;
    public int NumMels { get; init; } = 80;
    public int WindowLength { get; init; } = 400;
    public int HopLength { get; init; } = 160;
    public double LogMelFloor { get; init; } = 1e-6;
    public ConformerAsrSubsampling Subsampling { get; init; } = ConformerAsrSubsampling.Conv4x;
    /// <summary>Channels of the 8x depthwise-striding front end (Fast Conformer: 256).</summary>
    public int SubsamplingChannels { get; init; } = 256;
    public int EncoderDim { get; init; } = 256;
    public int NumEncoderLayers { get; init; } = 16;
    public int NumAttentionHeads { get; init; } = 4;
    public int FeedForwardMultiplier { get; init; } = 4;
    /// <summary>Hidden units of each Conformer feed-forward module when positive (widths that are not a whole multiple
    /// of the model width); zero uses <see cref="FeedForwardMultiplier"/>.</summary>
    public int FeedForwardUnits { get; init; }
    public int ConvKernel { get; init; } = 32;
    public ConformerAsrBlock Block { get; init; } = ConformerAsrBlock.Conformer;
    /// <summary>Whether sinusoidal absolute positions are added to the scaled input (always for the Transformer block).</summary>
    public bool AbsolutePositions { get; init; }
    /// <summary>Hidden units of the convolutional gating MLP (Branchformer and E-Branchformer).</summary>
    public int CgmlpDim { get; init; } = 2048;
    /// <summary>Depthwise kernel of E-Branchformer's merge convolution.</summary>
    public int MergeKernel { get; init; } = 31;
    /// <summary>Encoder layers (1-based) whose outputs get an intermediate CTC loss through the shared CTC layer.</summary>
    public int[] IntermediateCtcLayers { get; init; } = Array.Empty<int>();
    /// <summary>Weight of the mean intermediate CTC loss: L = (1 - w) L_CTC + w L_inter.</summary>
    public double IntermediateCtcWeight { get; init; }
    /// <summary>Activation of the Transformer encoder block's feed-forward network.</summary>
    public ConformerAsrFeedForward EncoderFeedForward { get; init; } = ConformerAsrFeedForward.Relu;
    /// <summary>Activation of the attention decoder's feed-forward networks.</summary>
    public ConformerAsrFeedForward DecoderFeedForward { get; init; } = ConformerAsrFeedForward.Relu;
    /// <summary>Causal 1-D convolutions (width 3, layer norm, ReLU) over the decoder's token embeddings, which give it
    /// positions in place of encodings (Mohamed et al. 2019, section 2.2); zero for none.</summary>
    public int DecoderContextConvolutions { get; init; }
    /// <summary>Width of the decoder's token embedding when context convolutions project it to the model width.</summary>
    public int DecoderEmbeddingDim { get; init; }
    /// <summary>Whether the encoder adds no positional encoding at all (the convolutional context supplies order).</summary>
    public bool NoPositions { get; init; }
    /// <summary>Whether the attention decoder's self-attention uses rotary positions instead of added sinusoids.</summary>
    public bool DecoderRotary { get; init; }
    /// <summary>Whether the decoder's output layer shares the token embedding's table (logits h E^T).</summary>
    public bool DecoderTiedOutput { get; init; }
    /// <summary>Channels of the 4x convolution subsampling; the encoder width when zero.</summary>
    public int Conv4xChannels { get; init; }
    /// <summary>The token that starts the decoder's input; the vocabulary's last when null (ESPnet's convention).</summary>
    public int? DecoderStartToken { get; init; }
    /// <summary>The token that ends a transcript; the vocabulary's last when null.</summary>
    public int? DecoderEndToken { get; init; }

    /// <summary>The start token a token list itself has, or else the blank, which no transcript holds. An output of another
    /// size than the list belongs to another tokenizer: there the last token, as in ESPnet.</summary>
    public static int SentenceStart(int vocabSize, string[] vocabulary) =>
        vocabSize == vocabulary.Length ? Marker(vocabulary, "<s>", "<sos>", "<bos>", "<sos/eos>") : vocabSize - 1;

    /// <summary>The end token, chosen like <see cref="SentenceStart"/>.</summary>
    public static int SentenceEnd(int vocabSize, string[] vocabulary) =>
        vocabSize == vocabulary.Length ? Marker(vocabulary, "</s>", "<eos>", "<sos/eos>") : vocabSize - 1;

    private static int Marker(string[] vocabulary, params string[] names) =>
        Math.Max(0, Array.FindIndex(vocabulary, token => Array.IndexOf(names, token) >= 0));
    /// <summary>Transformer decoder layers of a hybrid CTC/attention model (Watanabe et al. 2017); zero for none.</summary>
    public int AttentionDecoderLayers { get; init; }
    /// <summary>Feed-forward units of each attention-decoder layer.</summary>
    public int AttentionDecoderFeedForward { get; init; } = 2048;
    /// <summary>Layers of a second, right-to-left attention decoder (WeNet U2++'s <c>BiTransformerDecoder</c>); zero for
    /// none.</summary>
    public int ReverseDecoderLayers { get; init; }
    /// <summary>The right-to-left decoder's share of the attention loss (WeNet's <c>reverse_weight</c>).</summary>
    public double ReverseWeight { get; init; }
    /// <summary>Weight of the CTC loss in the hybrid objective: L = w L_CTC + (1 - w) L_attention.</summary>
    public double CtcWeight { get; init; } = 0.3;
    /// <summary>Label smoothing of the attention decoder's cross-entropy.</summary>
    public double LabelSmoothing { get; init; } = 0.1;
    /// <summary>Whether each intermediate prediction is fed back into the next layer's input (self-conditioned CTC,
    /// Nozaki and Komatsu 2021, Equation 9).</summary>
    public bool SelfConditioning { get; init; }
    /// <summary>Whether attention uses Transformer-XL relative positions (Dai et al. 2019), as Gulati et al. 2020 and NeMo's
    /// <c>rel_pos</c> do, in place of <see cref="RopeTheta"/>.</summary>
    public bool RelativePositions { get; init; }
    /// <summary>With relative positions, whether the blocks' input is scaled by the square root of the width (NeMo's
    /// <c>xscaling</c>, ESPnet's <c>rel_pos</c>).</summary>
    public bool ScaleInput { get; init; } = true;
    /// <summary>With relative positions, dropout on the blocks' input and in the Conformer blocks.</summary>
    public double DropoutRate { get; init; }
    /// <summary>Rotary base of the attention without relative positions; zero for none.</summary>
    public double RopeTheta { get; init; } = 10000.0;
    /// <summary>Encoder frames per attention chunk (streaming); zero attends over the whole input.</summary>
    public int AttentionChunkSize { get; init; }
    /// <summary>Whether the blocks see only past frames (causal attention and convolution), for streaming.</summary>
    public bool Causal { get; init; }
    /// <summary>Chunks before its own that a chunk's frames also attend to (cache-aware streaming's chunked-limited
    /// attention); zero keeps the chunks independent.</summary>
    public int AttentionLeftChunks { get; init; }
    /// <summary>A causal depthwise convolution without causal attention (cache-aware streaming).</summary>
    public bool CausalConvolution { get; init; }
    /// <summary>NeMo's <c>causal_downsampling</c> for the depthwise-separable striding: each stride-2 convolution pads
    /// two frames before and one after, on time and frequency, instead of one on each side.</summary>
    public bool CausalDownsampling { get; init; }
    /// <summary>How the log-mel features are normalized.</summary>
    public ConformerAsrFeatureNormalization FeatureNormalization { get; init; } = ConformerAsrFeatureNormalization.PerFeature;
    public ConformerAsrDecoder Decoder { get; init; } = ConformerAsrDecoder.Ctc;
    public int PredictionDim { get; init; } = 640;
    public int PredictionLayers { get; init; } = 1;
    /// <summary>The width of the prediction network's label embedding; zero uses <see cref="PredictionDim"/>.</summary>
    public int PredictionEmbeddingDim { get; init; }
    public int JointDim { get; init; } = 640;
    /// <summary>The durations a token-and-duration joint network chooses among (Parakeet-TDT: 0 to 4).</summary>
    public int[] Durations { get; init; } = { 0, 1, 2, 3, 4 };
    /// <summary>Output vocabulary, blank (0) included.</summary>
    public int VocabSize { get; init; } = 1024;
    public int FrequencyMasks { get; init; } = 2;
    public int FrequencyMaskWidth { get; init; } = 27;
    public int TimeMasks { get; init; } = 10;
    public double TimeMaskRatio { get; init; } = 0.05;
    /// <summary>FastEmit's λ on the transducer loss (Yu et al. 2021); zero for the plain loss.</summary>
    public double FastEmitLambda { get; init; }
}

/// <summary>
/// A Conformer speech recognizer (Gulati et al. 2020): log-mel features, a convolutional subsampling front end that
/// reduces the frame rate 4x, a linear layer and a stack of Conformer blocks (section 2, Figure 1), with either a CTC
/// layer or an RNN-T decoder (a single-layer LSTM prediction network and a joint network, section 3.1) on top.
/// SpecAugment (Park et al. 2019) masks the features in training (section 3.1).
/// </summary>
/// <remarks>
/// The subsampling is two 3x3 stride-2 2-D convolutions with ReLU (the convolution subsampling of Figure 1, as ESPnet and
/// NeMo build it). With <see cref="ConformerAsrConfiguration.RelativePositions"/> the blocks use the paper's Transformer-XL
/// relative positional encoding (<see cref="RelativeConformerLayer{T}"/>); otherwise they are
/// <see cref="ConformerBlockLayer{T}"/>, with rotary positions or none. The layers are added to the owner's list.
/// </remarks>
internal sealed class ConformerAsrNetwork<T> : ILayerAliasOwner<T>
{
    /// <inheritdoc />
    public void RebindLayerAliases(IReadOnlyList<ILayer<T>> previousLayers, IReadOnlyList<ILayer<T>> replacementLayers)
        => LayerAliasGraph.Rebind(this, previousLayers, replacementLayers);

    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly ConformerAsrConfiguration _o;
    // The output size and the sentence tokens: a loaded model brings its own.
    private int _vocabSize;
    private int? _decoderStart, _decoderEnd;
    private readonly MelSpectrogram<T> _mel;
    private readonly int _subsampledBins;

    /// <summary>Takes over the sentence tokens of the options a saved model restored, and the output size of its layers: the
    /// options follow a vocabulary replaced after the model was built, the layers do not.</summary>
    /// <exception cref="ArgumentException">A sentence token has no output.</exception>
    public void UseVocabularyOf(ConformerAsrConfiguration options, int[]? savedSentenceTokens = null)
    {
        int? start = savedSentenceTokens?[0] ?? options.DecoderStartToken, end = savedSentenceTokens?[1] ?? options.DecoderEndToken;
        int outputs = (TokenEmbedding ?? Embedding)?.VocabularySize ?? CtcHead?.GetOutputShape()[0] ?? options.VocabSize;
        // A copy gets its outputs and tokens after it is built, and they are checked then.
        if (options.AttentionDecoderLayers > 0 && !AiDotNet.Models.CloneEngine.IsRebuildingModel)
        {
            RequireOutput(start, "start");
            RequireOutput(end, "end");
        }

        _vocabSize = outputs;
        _decoderStart = start;
        _decoderEnd = end;

        void RequireOutput(int? token, string name)
        {
            if (token < 0 || token >= outputs)
                throw new ArgumentException(
                    $"The {name} token {token} is outside the {outputs} outputs. Set it to a token of the vocabulary.", nameof(options));
        }
    }

    /// <summary>The number of outputs the layers were built with.</summary>
    public int VocabSize => _vocabSize;

    public ConformerAsrNetwork(IEngine engine, List<LayerBase<T>> layers, ConformerAsrConfiguration options)
    {
        _constructionEngine = engine ?? throw new ArgumentNullException(nameof(engine));
        _o = options ?? throw new ArgumentNullException(nameof(options));
        UseVocabularyOf(options);
        TLayer Own<TLayer>(TLayer layer) where TLayer : LayerBase<T>
        {
            layers.Add(layer);
            return layer;
        }
        var identity = (IActivationFunction<T>)new IdentityActivation<T>();
        // The layer before a dense layer in the list is not always the one that feeds it, so each states its input width:
        // sized on the wrong one when the weights are read first, it was replaced in the first training step.
        DenseLayer<T> Dense(int inputs, int outputs)
        {
            var layer = Own(new DenseLayer<T>(outputs, identity));
            layer.ResolveShapesOnly(new[] { inputs });
            return layer;
        }
        int d = _o.EncoderDim;
        if (d % _o.NumAttentionHeads != 0)
            throw new ArgumentException($"EncoderDim {d} must divide into {_o.NumAttentionHeads} heads.", nameof(options));
        _mel = new MelSpectrogram<T>(sampleRate: _o.SampleRate, nMels: _o.NumMels, nFft: _o.WindowLength,
            hopLength: _o.HopLength, logMel: true, logOffset: _o.LogMelFloor);
        if (_o.Subsampling == ConformerAsrSubsampling.RawWaveformStem)
        {
            var tanh = (IActivationFunction<T>)new TanhActivation<T>();
            var gelu = (IActivationFunction<T>)new GELUActivation<T>();
            StemConvs.Add(Own(new Conv1DLayer<T>(inputChannels: 1, outputChannels: d, kernelSize: 127, dilation: 1, stride: 64, padding: 0, activation: tanh)));
            StemNorm = Own(new GroupNormalizationLayer<T>(1, d));
            StemConvs.Add(Own(new Conv1DLayer<T>(inputChannels: d, outputChannels: 2 * d, kernelSize: 7, dilation: 1, stride: 3, padding: 0, activation: gelu)));
            StemConvs.Add(Own(new Conv1DLayer<T>(inputChannels: 2 * d, outputChannels: d, kernelSize: 3, dilation: 1, stride: 2, padding: 0, activation: gelu)));
            _subsampledBins = 1;
            _channels = d;
        }
        else if (_o.Subsampling == ConformerAsrSubsampling.VggBlocks)
        {
            int[] widths = { 64, 128 };
            int inChannels = 1, bins = _o.NumMels;
            foreach (int c in widths)
            {
                for (int k = 0; k < 2; k++)
                {
                    VggConvs.Add(Own(new Conv2DLayer<T>(inChannels, c, 3, 3, 1, 1, 1, 1)));
                    VggNorms.Add(Own(new LayerNormalizationLayer<T>(c)));
                    inChannels = c;
                }
                bins /= 2;
            }
            _subsampledBins = bins;
            _channels = widths[widths.Length - 1];
        }
        else if (_o.Subsampling == ConformerAsrSubsampling.Conv4x)
        {
            int c = _o.Conv4xChannels > 0 ? _o.Conv4xChannels : d;
            FirstConv = Own(new Conv2DLayer<T>(1, c, 3, 3, 2, 2, 0, 0));
            SecondConv = Own(new Conv2DLayer<T>(c, c, 3, 3, 2, 2, 0, 0));
            _subsampledBins = Subsampled(Subsampled(_o.NumMels));
            _channels = c;
        }
        else
        {
            int c = _o.SubsamplingChannels;
            // Causal downsampling pads explicitly (two before, one after) and the convolutions add none.
            int pad = _o.CausalDownsampling ? 0 : 1;
            Func<int, int> stride = _o.CausalDownsampling ? CausalStrided : Padded;
            FirstConv = Own(new Conv2DLayer<T>(1, c, 3, 3, 2, 2, pad, pad));
            int stages = _o.Subsampling == ConformerAsrSubsampling.DepthwiseStriding4x ? 1 : 2;
            _subsampledBins = stride(_o.NumMels);
            for (int s = 0; s < stages; s++)
            {
                DepthwiseStages.Add(Own(new DepthwiseSeparableConvolutionalLayer<T>(c, 3, stride: 2, padding: pad, activation: (IActivationFunction<T>)new ReLUActivation<T>())));
                _subsampledBins = stride(_subsampledBins);
            }
            _channels = c;
        }
        if (_subsampledBins <= 0) throw new ArgumentException("Too few mel bins for two stride-2 3x3 convolutions.", nameof(options));
        if (_o.Subsampling != ConformerAsrSubsampling.RawWaveformStem) InputProjection = Dense(_channels * _subsampledBins, d);
        if (_o.RelativePositions)
        {
            if (_o.Block == ConformerAsrBlock.Transformer) throw new ArgumentException("The Transformer block has no relative positions.", nameof(options));
            if (_o.DropoutRate > 0) InputDropout = Own(new DropoutLayer<T>(_o.DropoutRate));
        }
        for (int i = 0; i < _o.NumEncoderLayers; i++)
        {
            if (_o.Block == ConformerAsrBlock.Conformer && _o.RelativePositions)
                Blocks.Add(Own(new RelativeConformerLayer<T>(d, _o.NumAttentionHeads, _o.FeedForwardUnits > 0 ? _o.FeedForwardUnits : d * _o.FeedForwardMultiplier,
                    _o.ConvKernel, _o.DropoutRate, _o.AttentionChunkSize, _o.AttentionLeftChunks, _o.Causal, _o.CausalConvolution)));
            else if (_o.Block == ConformerAsrBlock.Conformer)
                Blocks.Add(Own(new ConformerBlockLayer<T>(d, _o.NumAttentionHeads, _o.FeedForwardMultiplier, _o.ConvKernel,
                    ropeTheta: _o.RopeTheta, attentionChunkSize: _o.AttentionChunkSize, causal: _o.Causal,
                    attentionLeftChunks: _o.AttentionLeftChunks, causalConvolution: _o.CausalConvolution,
                    feedForwardUnits: _o.FeedForwardUnits)));
            else if (_o.Block == ConformerAsrBlock.Transformer) TransformerBlocks.Add(new TransformerBlock(_o, layer => Own(layer)));
            else BranchBlocks.Add(new BranchBlock(_o, layer => Own(layer)));
        }
        foreach (int layer in _o.IntermediateCtcLayers)
            if (layer < 1 || layer >= _o.NumEncoderLayers)
                throw new ArgumentException($"Intermediate CTC layer {layer} is not below the last of {_o.NumEncoderLayers}.", nameof(options));
        if (_o.IntermediateCtcLayers.Distinct().Count() != _o.IntermediateCtcLayers.Length)
            // Each listed layer taps the encoder once; a repeated index would name one tap twice.
            throw new ArgumentException("Intermediate CTC layers must be distinct.", nameof(options));
        if (_o.SelfConditioning || _o.Block == ConformerAsrBlock.Transformer)
            CtcNorm = Own(new LayerNormalizationLayer<T>(d));
        if (_o.Decoder == ConformerAsrDecoder.None) return;
        if (_o.Decoder is ConformerAsrDecoder.Ctc or ConformerAsrDecoder.Attention)
        {
            if (_o.Decoder == ConformerAsrDecoder.Ctc) CtcHead = Dense(d, _vocabSize);
            else if (_o.AttentionDecoderLayers <= 0) throw new ArgumentException("An attention-only network needs decoder layers.", nameof(options));
            if (_o.SelfConditioning) Conditioning = Dense(_vocabSize, d);
            if (_o.AttentionDecoderLayers > 0)
            {
                // The last token is the start and end of a sentence, as ESPnet sets them.
                int embedding = _o.DecoderEmbeddingDim > 0 ? _o.DecoderEmbeddingDim : d;
                TokenEmbedding = Own(new EmbeddingLayer<T>(_vocabSize, embedding));
                for (int i = 0; i < _o.DecoderContextConvolutions; i++)
                {
                    DecoderContextConvs.Add(Own(new Conv1DLayer<T>(inputChannels: embedding, outputChannels: embedding, kernelSize: 3, dilation: 1, stride: 1, padding: 0, activation: identity)));
                    DecoderContextNorms.Add(Own(new LayerNormalizationLayer<T>(embedding)));
                }
                if (embedding != d) DecoderEmbeddingProjection = Dense(embedding, d);
                for (int i = 0; i < _o.AttentionDecoderLayers; i++) DecoderBlocks.Add(new DecoderBlock(_o, layer => Own(layer)));
                DecoderNorm = Own(new LayerNormalizationLayer<T>(d));
                DecoderOutput = _o.DecoderTiedOutput ? Own(new TiedEmbeddingHeadLayer<T>(TokenEmbedding)) : Dense(d, _vocabSize);
                if (_o.ReverseDecoderLayers > 0)
                {
                    // WeNet's right decoder: its own embedding, layers, norm and output over the reversed transcript.
                    if (embedding != d || DecoderContextConvs.Count > 0 || _o.DecoderTiedOutput)
                        throw new ArgumentException("A right-to-left decoder takes a plain, untied decoder at the encoder's width.", nameof(options));
                    ReverseTokenEmbedding = Own(new EmbeddingLayer<T>(_vocabSize, d));
                    for (int i = 0; i < _o.ReverseDecoderLayers; i++) ReverseDecoderBlocks.Add(new DecoderBlock(_o, layer => Own(layer)));
                    ReverseDecoderNorm = Own(new LayerNormalizationLayer<T>(d));
                    ReverseDecoderOutput = Dense(d, _vocabSize);
                }
            }
            return;
        }
        // The prediction network reads the previous label, the blank (0) standing for "no label yet".
        Embedding = Own(new EmbeddingLayer<T>(_vocabSize, _o.PredictionEmbeddingDim > 0 ? _o.PredictionEmbeddingDim : _o.PredictionDim));
        for (int i = 0; i < _o.PredictionLayers; i++) PredictionLstms.Add(Own(new LSTMLayer<T>(_o.PredictionDim)));
        JointEncoder = Dense(d, _o.JointDim);
        JointPrediction = Own(new BiasFreeLinearLayer<T>(_o.PredictionDim, _o.JointDim));
        JointOutput = Dense(_o.JointDim, _vocabSize + (_o.Decoder == ConformerAsrDecoder.TokenAndDuration ? _o.Durations.Length : 0));
    }

    private readonly int _channels;

    private static int Subsampled(int length) => length < 3 ? 0 : (length - 3) / 2 + 1;

    // A 3x3 stride-2 convolution with padding 1.
    private static int Padded(int length) => (length - 1) / 2 + 1;

    // A width-3 stride-2 convolution after two frames of padding before and one after (causal downsampling).
    private static int CausalStrided(int length) => length / 2 + 1;

    // NeMo's CausalConv2D padding: two before and one after on the last two axes.
    private Tensor<T> CausalPad(Tensor<T> x) => _o.CausalDownsampling ? _engine.TensorConstantPad(x, new[] { 2, 1, 2, 1 }, NumOps.Zero) : x;

    public Conv2DLayer<T>? FirstConv { get; }
    public List<Conv1DLayer<T>> StemConvs { get; } = new();
    public List<Conv2DLayer<T>> VggConvs { get; } = new();
    public List<LayerNormalizationLayer<T>> VggNorms { get; } = new();
    public List<Conv1DLayer<T>> DecoderContextConvs { get; } = new();
    public List<LayerNormalizationLayer<T>> DecoderContextNorms { get; } = new();
    public DenseLayer<T>? DecoderEmbeddingProjection { get; }
    public GroupNormalizationLayer<T>? StemNorm { get; }
    public Conv2DLayer<T>? SecondConv { get; }
    public List<DepthwiseSeparableConvolutionalLayer<T>> DepthwiseStages { get; } = new();
    public DenseLayer<T>? InputProjection { get; }
    /// <summary>The dropout on the input of the blocks with relative positions (NeMo's <c>dropout_pre_encoder</c>).</summary>
    public DropoutLayer<T>? InputDropout { get; }
    public List<LayerBase<T>> Blocks { get; } = new();
    public List<BranchBlock> BranchBlocks { get; } = new();

    /// <summary>
    /// A Branchformer or E-Branchformer block (ESPnet's <c>BranchformerEncoderLayer</c> and <c>EBranchformerEncoderLayer</c>).
    /// The global branch is pre-norm self-attention; the local branch is the convolutional gating MLP: a linear layer
    /// with GELU, the convolutional spatial gating unit (half the channels layer-normalized, convolved depthwise over time
    /// and multiplied into the other half) and a linear layer back (Peng et al. 2022, section 3.2). Branchformer merges
    /// by concatenation and projection; E-Branchformer adds a depthwise convolution over the concatenation with a
    /// residual before projecting, and wraps the branches in half-step macaron feed-forward modules (Kim et al. 2022,
    /// section 3). Both close with a layer norm.
    /// </summary>
    internal sealed class BranchBlock
    {
        public BranchBlock(ConformerAsrConfiguration o, Func<LayerBase<T>, LayerBase<T>> own)
        {
            int d = o.EncoderDim, c = o.CgmlpDim;
            var identity = (IActivationFunction<T>)new IdentityActivation<T>();
            var swish = (IActivationFunction<T>)new SwishActivation<T>();
            var gelu = (IActivationFunction<T>)new GELUActivation<T>();
            Enhanced = o.Block == ConformerAsrBlock.EBranchformer;
            TLayer Own<TLayer>(TLayer layer) where TLayer : LayerBase<T> { own(layer); return layer; }
            if (Enhanced)
            {
                FeedForwardNorm = Own(new LayerNormalizationLayer<T>(d));
                FeedForwardExpand = Own(new FullyConnectedLayer<T>(d, d * o.FeedForwardMultiplier, swish));
                FeedForwardProject = Own(new FullyConnectedLayer<T>(d * o.FeedForwardMultiplier, d, identity));
            }
            AttentionNorm = Own(new LayerNormalizationLayer<T>(d));
            if (o.RelativePositions) Attention = Own(new RelativePositionAttentionLayer<T>(d, o.NumAttentionHeads, o.DropoutRate));
            else
            {
                var attention = new MultiHeadAttentionLayer<T>(o.NumAttentionHeads, d / o.NumAttentionHeads);
                if (o.RopeTheta > 0) attention.ConfigurePositionalEncoding(PositionalEncodingType.Rotary, o.RopeTheta, 2048);
                Attention = Own(attention);
            }
            MlpNorm = Own(new LayerNormalizationLayer<T>(d));
            ChannelExpand = Own(new FullyConnectedLayer<T>(d, c, gelu));
            GateNorm = Own(new LayerNormalizationLayer<T>(c / 2));
            GateConv = Own(new DepthwiseConv1DLayer<T>(c / 2, o.ConvKernel, multiplier: 1, stride: 1, padding: o.ConvKernel / 2, activation: identity));
            ChannelProject = Own(new FullyConnectedLayer<T>(c / 2, d, identity));
            if (Enhanced)
                MergeConv = Own(new DepthwiseConv1DLayer<T>(2 * d, o.MergeKernel, multiplier: 1, stride: 1, padding: o.MergeKernel / 2, activation: identity));
            MergeProject = Own(new FullyConnectedLayer<T>(2 * d, d, identity));
            if (Enhanced)
            {
                MacaronNorm = Own(new LayerNormalizationLayer<T>(d));
                MacaronExpand = Own(new FullyConnectedLayer<T>(d, d * o.FeedForwardMultiplier, swish));
                MacaronProject = Own(new FullyConnectedLayer<T>(d * o.FeedForwardMultiplier, d, identity));
            }
            FinalNorm = Own(new LayerNormalizationLayer<T>(d));
        }

        public bool Enhanced { get; }
        public LayerNormalizationLayer<T>? FeedForwardNorm { get; }
        public FullyConnectedLayer<T>? FeedForwardExpand { get; }
        public FullyConnectedLayer<T>? FeedForwardProject { get; }
        public LayerNormalizationLayer<T> AttentionNorm { get; }
        public LayerBase<T> Attention { get; }
        public LayerNormalizationLayer<T> MlpNorm { get; }
        public FullyConnectedLayer<T> ChannelExpand { get; }
        public LayerNormalizationLayer<T> GateNorm { get; }
        public DepthwiseConv1DLayer<T> GateConv { get; }
        public FullyConnectedLayer<T> ChannelProject { get; }
        public DepthwiseConv1DLayer<T>? MergeConv { get; }
        public FullyConnectedLayer<T> MergeProject { get; }
        public LayerNormalizationLayer<T>? MacaronNorm { get; }
        public FullyConnectedLayer<T>? MacaronExpand { get; }
        public FullyConnectedLayer<T>? MacaronProject { get; }
        public LayerNormalizationLayer<T> FinalNorm { get; }

        // A depthwise convolution over time of [L, C] features.
        private static Tensor<T> ConvolveTime(IEngine engine, DepthwiseConv1DLayer<T> conv, Tensor<T> x)
        {
            int length = x.Shape[0], channels = x.Shape[1];
            var y = conv.Forward(engine.TensorPermute(engine.Reshape(x, new[] { 1, length, channels }), new[] { 0, 2, 1 }));
            return engine.Reshape(engine.TensorPermute(y, new[] { 0, 2, 1 }), new[] { length, channels });
        }

        /// <summary>The block's output <c>[L, D]</c> of <c>[L, D]</c>.</summary>
        public Tensor<T> Forward(IEngine engine, Tensor<T> x)
        {
            var half = NumOps.FromDouble(0.5);
            int length = x.Shape[0], d = x.Shape[1];
            if (FeedForwardNorm is not null && FeedForwardExpand is not null && FeedForwardProject is not null)
                x = engine.TensorAdd(x, engine.TensorMultiplyScalar(FeedForwardProject.Forward(FeedForwardExpand.Forward(FeedForwardNorm.Forward(x))), half));
            var global = engine.Reshape(Attention.Forward(engine.Reshape(AttentionNorm.Forward(x), new[] { 1, length, d })), new[] { length, d });
            var hidden = ChannelExpand.Forward(MlpNorm.Forward(x));
            int c = hidden.Shape[1] / 2;
            var gate = ConvolveTime(engine, GateConv, GateNorm.Forward(engine.TensorSlice(hidden, new[] { 0, c }, new[] { length, c })));
            var local = ChannelProject.Forward(engine.TensorMultiply(engine.TensorSlice(hidden, new[] { 0, 0 }, new[] { length, c }), gate));
            var merged = engine.TensorConcatenate(new[] { global, local }, 1);
            if (MergeConv is not null) merged = engine.TensorAdd(merged, ConvolveTime(engine, MergeConv, merged));
            x = engine.TensorAdd(x, MergeProject.Forward(merged));
            if (MacaronNorm is not null && MacaronExpand is not null && MacaronProject is not null)
                x = engine.TensorAdd(x, engine.TensorMultiplyScalar(MacaronProject.Forward(MacaronExpand.Forward(MacaronNorm.Forward(x))), half));
            return FinalNorm.Forward(x);
        }
    }
    public DenseLayer<T>? CtcHead { get; }
    /// <summary>The layer norm before the CTC layer (self-conditioned CTC's Equation 6; the Transformer encoder's final norm).</summary>
    public LayerNormalizationLayer<T>? CtcNorm { get; }
    /// <summary>Self-conditioned CTC's shared Linear_{|V|->D} that feeds each intermediate prediction back.</summary>
    public DenseLayer<T>? Conditioning { get; }
    public List<TransformerBlock> TransformerBlocks { get; } = new();
    public EmbeddingLayer<T>? TokenEmbedding { get; }
    public List<DecoderBlock> DecoderBlocks { get; } = new();
    public LayerNormalizationLayer<T>? DecoderNorm { get; }
    public LayerBase<T>? DecoderOutput { get; }
    public EmbeddingLayer<T>? ReverseTokenEmbedding { get; }
    public List<DecoderBlock> ReverseDecoderBlocks { get; } = new();
    public LayerNormalizationLayer<T>? ReverseDecoderNorm { get; }
    public DenseLayer<T>? ReverseDecoderOutput { get; }

    /// <summary>The start-and-end-of-sentence token of the attention decoder: the vocabulary's last.</summary>
    public int SentenceBoundary => _vocabSize - 1;

    /// <summary>The token that starts the decoder's input.</summary>
    public int StartToken => _decoderStart ?? SentenceBoundary;

    /// <summary>The token that ends a transcript.</summary>
    public int EndToken => _decoderEnd ?? SentenceBoundary;

    /// <summary>The start and the end token of the attention decoder, or null without one.</summary>
    public int[]? SentenceTokens => _o.AttentionDecoderLayers > 0 ? new[] { StartToken, EndToken } : null;

    /// <summary>A feed-forward network of the given activation: ReLU or GELU between two linear layers, or a SwiGLU gate.</summary>
    internal sealed class FeedForward
    {
        private readonly bool _gated;

        public FeedForward(int d, int units, ConformerAsrFeedForward kind, Func<LayerBase<T>, LayerBase<T>> own)
        {
            _gated = kind == ConformerAsrFeedForward.SwiGlu;
            var activation = kind == ConformerAsrFeedForward.Gelu ? (IActivationFunction<T>)new GELUActivation<T>()
                : kind == ConformerAsrFeedForward.Relu ? new ReLUActivation<T>() : new IdentityActivation<T>();
            Expand = new FullyConnectedLayer<T>(d, _gated ? 2 * units : units, activation);
            Project = new FullyConnectedLayer<T>(units, d, (IActivationFunction<T>)new IdentityActivation<T>());
            own(Expand);
            own(Project);
        }

        public FullyConnectedLayer<T> Expand { get; }
        public FullyConnectedLayer<T> Project { get; }

        public Tensor<T> Forward(IEngine engine, Tensor<T> x)
        {
            var h = Expand.Forward(x);
            if (_gated)
            {
                var shape = h.Shape.ToArray();
                int rank = shape.Length, units = shape[rank - 1] / 2;
                var start = new int[rank];
                var length = (int[])shape.Clone();
                length[rank - 1] = units;
                var gate = engine.TensorSlice(h, start, length);
                start[rank - 1] = units;
                h = engine.TensorMultiply(engine.Swish(gate), engine.TensorSlice(h, start, length));
            }
            return Project.Forward(h);
        }
    }

    /// <summary>A pre-norm Transformer decoder layer (ESPnet's <c>DecoderLayer</c>): causal self-attention, attention over
    /// the encoder output and a feed-forward network, each with a residual.</summary>
    internal sealed class DecoderBlock
    {
        public DecoderBlock(ConformerAsrConfiguration o, Func<LayerBase<T>, LayerBase<T>> own)
        {
            int d = o.EncoderDim;
            TLayer Own<TLayer>(TLayer layer) where TLayer : LayerBase<T> { own(layer); return layer; }
            SelfNorm = Own(new LayerNormalizationLayer<T>(d));
            var self = new MultiHeadAttentionLayer<T>(o.NumAttentionHeads, d / o.NumAttentionHeads) { UseCausalMask = true };
            if (o.DecoderRotary) self.ConfigurePositionalEncoding(PositionalEncodingType.Rotary, o.RopeTheta > 0 ? o.RopeTheta : 10000.0, 2048);
            SelfAttention = Own(self);
            SourceNorm = Own(new LayerNormalizationLayer<T>(d));
            SourceAttention = Own(new MultiHeadAttentionLayer<T>(o.NumAttentionHeads, d / o.NumAttentionHeads));
            FeedForwardNorm = Own(new LayerNormalizationLayer<T>(d));
            Network = new FeedForward(d, o.AttentionDecoderFeedForward, o.DecoderFeedForward, own);
        }

        public LayerNormalizationLayer<T> SelfNorm { get; }
        public MultiHeadAttentionLayer<T> SelfAttention { get; }
        public LayerNormalizationLayer<T> SourceNorm { get; }
        public MultiHeadAttentionLayer<T> SourceAttention { get; }
        public LayerNormalizationLayer<T> FeedForwardNorm { get; }
        public FeedForward Network { get; }

        /// <summary>Tokens' states <c>[1, n, D]</c> given the encoder output <c>[1, L, D]</c>.</summary>
        public Tensor<T> Forward(IEngine engine, Tensor<T> x, Tensor<T> memory)
        {
            x = engine.TensorAdd(x, SelfAttention.Forward(SelfNorm.Forward(x)));
            x = engine.TensorAdd(x, SourceAttention.Forward(SourceNorm.Forward(x), memory));
            return engine.TensorAdd(x, Network.Forward(engine, FeedForwardNorm.Forward(x)));
        }
    }

    /// <summary>The attention decoder's logits <c>[n, VocabSize]</c> for a token history, reading the encoder output
    /// <c>[L, D]</c>: embedding scaled by sqrt(D) plus sinusoidal positions, the decoder layers and a final norm.</summary>
    public Tensor<T> DecoderLogits(IReadOnlyList<int> tokens, Tensor<T> encoded) => DecoderLogits(tokens, encoded, reverse: false);

    /// <summary>The left-to-right or, with <paramref name="reverse"/>, the right-to-left decoder's logits.</summary>
    public Tensor<T> DecoderLogits(IReadOnlyList<int> tokens, Tensor<T> encoded, bool reverse)
    {
        var embeddingLayer = reverse ? ReverseTokenEmbedding : TokenEmbedding;
        var norm = reverse ? ReverseDecoderNorm : DecoderNorm;
        LayerBase<T>? output = reverse ? ReverseDecoderOutput : DecoderOutput;
        if (embeddingLayer is null || norm is null || output is null)
            throw new InvalidOperationException(reverse ? "This network has no right-to-left decoder." : "This network has no attention decoder.");
        int n = tokens.Count, d = _o.EncoderDim;
        var tokenValues = new double[n];
        for (int i = 0; i < n; i++) tokenValues[i] = tokens[i];
        var ids = new Tensor<T>(ConversionsHelper.FromDoubles<T>(tokenValues), new[] { 1, n });
        int embedding = _o.DecoderEmbeddingDim > 0 ? _o.DecoderEmbeddingDim : d;
        var x = _engine.Reshape(embeddingLayer.Forward(ids), new[] { n, embedding });
        for (int i = 0; i < DecoderContextConvs.Count; i++)
        {
            // Causal: two frames of left padding, so position i sees tokens i - 2 to i.
            var padded = _engine.TensorConstantPad(_engine.TensorPermute(_engine.Reshape(x, new[] { 1, n, embedding }), new[] { 0, 2, 1 }), new[] { 2, 0 }, NumOps.Zero);
            var y = _engine.Reshape(_engine.TensorPermute(DecoderContextConvs[i].Forward(padded), new[] { 0, 2, 1 }), new[] { n, embedding });
            x = _engine.ReLU(DecoderContextNorms[i].Forward(y));
        }
        if (DecoderEmbeddingProjection is not null) x = DecoderEmbeddingProjection.Forward(x);
        x = _o.DecoderRotary || DecoderContextConvs.Count > 0 ? _engine.Reshape(x, new[] { 1, n, d })
            : _engine.Reshape(_engine.TensorAdd(_engine.TensorMultiplyScalar(x, NumOps.FromDouble(Math.Sqrt(d))), Positions(n, d)), new[] { 1, n, d });
        // The decoder reads the encoder's normalized output (the Transformer encoder's final norm).
        var memory = _engine.Reshape(CtcNorm is not null ? CtcNorm.Forward(encoded) : encoded, new[] { 1, encoded.Shape[0], d });
        foreach (var block in reverse ? ReverseDecoderBlocks : DecoderBlocks) x = block.Forward(_engine, x, memory);
        return output.Forward(_engine.Reshape(norm.Forward(x), new[] { n, d }));
    }

    /// <summary>The attention decoder's label-smoothed cross-entropy of a transcript: it reads the boundary token then
    /// the labels, and predicts the labels then the boundary token (Watanabe et al. 2017, section 3.2). With a
    /// right-to-left decoder, L = (1 - r) L_left-to-right + r L_right-to-left, the second over the reversed transcript
    /// (WeNet U2++).</summary>
    public Tensor<T> AttentionLoss(Tensor<T> encoded, IReadOnlyList<int> labels)
    {
        var forward = DirectionalAttentionLoss(encoded, labels, reverse: false);
        if (ReverseDecoderBlocks.Count == 0) return forward;
        double r = _o.ReverseWeight;
        var backward = DirectionalAttentionLoss(encoded, labels.Reverse().ToArray(), reverse: true);
        return _engine.TensorAdd(_engine.TensorMultiplyScalar(forward, NumOps.FromDouble(1 - r)), _engine.TensorMultiplyScalar(backward, NumOps.FromDouble(r)));
    }

    private Tensor<T> DirectionalAttentionLoss(Tensor<T> encoded, IReadOnlyList<int> labels, bool reverse)
    {
        var input = new List<int> { StartToken };
        input.AddRange(labels);
        var logits = DecoderLogits(input, encoded, reverse);
        int n = input.Count, v = _vocabSize;
        double smooth = _o.LabelSmoothing;
        var weightValues = new double[n * v];
        for (int i = 0; i < n; i++)
        {
            int target = i < labels.Count ? labels[i] : EndToken;
            for (int k = 0; k < v; k++)
                weightValues[i * v + k] = -((k == target ? 1 - smooth : 0) + smooth / v) / n;
        }
        var weights = new Tensor<T>(ConversionsHelper.FromDoubles<T>(weightValues), new[] { n, v });
        return _engine.ReduceSum(_engine.TensorMultiply(_engine.TensorLogSoftmax(logits, axis: -1), weights), new[] { 0, 1 }, keepDims: false);
    }

    /// <summary>Greedy attention decoding: the most likely next token until the boundary token or
    /// <paramref name="maxLength"/> tokens. <paramref name="confidence"/> is the mean probability the decoder gave those
    /// tokens, the boundary token not included (0 without any).</summary>
    public List<int> GreedyAttention(Tensor<T> encoded, out double confidence, int maxLength)
    {
        var choices = new List<Tensor<T>>();
        var tokens = new List<int> { StartToken };
        for (int step = 0; step < maxLength; step++)
        {
            BuildCancellation.ThrowIfRequested();
            var logits = DecoderLogits(tokens, encoded);
            int last = tokens.Count - 1;
            var next = _engine.TensorSlice(logits, new[] { last, 0 }, new[] { 1, _vocabSize });
            int best = AudioEngineOps.FirstArgMaxSequential(_engine, next);
            if (best == EndToken) break;
            tokens.Add(best);
            choices.Add(Chosen(_engine, _engine.TensorLogSoftmax(_engine.Reshape(next, new[] { 1, 1, _vocabSize }), axis: -1)));
        }
        tokens.RemoveAt(0);
        confidence = MeanProbability(_engine, choices);
        return tokens;
    }

    /// <summary>A pre-norm Transformer encoder layer: x + MHSA(LN(x)), then + FFN(LN(x)) with ReLU.</summary>
    internal sealed class TransformerBlock
    {
        public TransformerBlock(ConformerAsrConfiguration o, Func<LayerBase<T>, LayerBase<T>> own)
        {
            int d = o.EncoderDim;
            TLayer Own<TLayer>(TLayer layer) where TLayer : LayerBase<T> { own(layer); return layer; }
            AttentionNorm = Own(new LayerNormalizationLayer<T>(d));
            var attention = new MultiHeadAttentionLayer<T>(o.NumAttentionHeads, d / o.NumAttentionHeads);
            // A positive rotary base gives rotary attention (Moonshine); otherwise positions are added sinusoids.
            if (o.RopeTheta > 0) attention.ConfigurePositionalEncoding(PositionalEncodingType.Rotary, o.RopeTheta, 2048);
            Attention = Own(attention);
            FeedForwardNorm = Own(new LayerNormalizationLayer<T>(d));
            Network = new FeedForward(d, d * o.FeedForwardMultiplier, o.EncoderFeedForward, own);
        }

        public LayerNormalizationLayer<T> AttentionNorm { get; }
        public MultiHeadAttentionLayer<T> Attention { get; }
        public LayerNormalizationLayer<T> FeedForwardNorm { get; }
        public FeedForward Network { get; }

        public Tensor<T> Forward(IEngine engine, Tensor<T> x)
        {
            int length = x.Shape[0], d = x.Shape[1];
            x = engine.TensorAdd(x, engine.Reshape(Attention.Forward(engine.Reshape(AttentionNorm.Forward(x), new[] { 1, length, d })), new[] { length, d }));
            return engine.TensorAdd(x, Network.Forward(engine, FeedForwardNorm.Forward(x)));
        }
    }
    public EmbeddingLayer<T>? Embedding { get; }
    public List<LSTMLayer<T>> PredictionLstms { get; } = new();
    public DenseLayer<T>? JointEncoder { get; }
    public BiasFreeLinearLayer<T>? JointPrediction { get; }
    public DenseLayer<T>? JointOutput { get; }

    public ConformerAsrConfiguration Configuration => _o;

    /// <summary>Encoder frames of <paramref name="melFrames"/> log-mel frames.</summary>
    public int EncodedLength(int melFrames) => _o.Subsampling switch
    {
        ConformerAsrSubsampling.Conv4x => Subsampled(Subsampled(melFrames)),
        ConformerAsrSubsampling.RawWaveformStem => ((melFrames - 127) / 64 + 1 - 7) / 3 + 1 is int y ? Subsampled(y) : 0,
        ConformerAsrSubsampling.DepthwiseStriding4x when _o.CausalDownsampling => CausalStrided(CausalStrided(melFrames)),
        ConformerAsrSubsampling.DepthwiseStriding4x => Padded(Padded(melFrames)),
        _ when _o.CausalDownsampling => CausalStrided(CausalStrided(CausalStrided(melFrames))),
        _ => Padded(Padded(Padded(melFrames))),
    };

    /// <summary>Encoder frames of a waveform of <paramref name="samples"/> samples.</summary>
    public int EncodedLengthOf(int samples) => EncodedLength(
        _o.Subsampling == ConformerAsrSubsampling.RawWaveformStem ? samples : (samples - _o.WindowLength % 2) / _o.HopLength + 1);

    /// <summary><see cref="EncodedLength"/> of the centered log-mel frames of a waveform, <c>samples / hop + 1</c> (one sample
    /// fewer with an odd window), as a relation to the samples: the subsampling convolutions as one window over them.</summary>
    public AxisRelation EncodedFrames
    {
        get
        {
            int hop = _o.HopLength, odd = _o.WindowLength % 2;
            AxisRelation Window(int kernel, int stride, int padding) => AxisRelation.Window(TensorAxis.Features, kernel, stride, padding);
            return _o.Subsampling switch
            {
                ConformerAsrSubsampling.Conv4x => Window(6 * hop + odd, 4 * hop, 0),
                ConformerAsrSubsampling.RawWaveformStem => Window(895, 384, 0),
                ConformerAsrSubsampling.DepthwiseStriding4x when _o.CausalDownsampling => Window(hop + odd, 4 * hop, 2 * hop),
                ConformerAsrSubsampling.DepthwiseStriding4x => Window(2 + odd, 4 * hop, 1),
                ConformerAsrSubsampling.DepthwiseStriding8x when _o.CausalDownsampling => Window(hop + odd, 8 * hop, 4 * hop),
                ConformerAsrSubsampling.DepthwiseStriding8x => Window(2 + odd, 8 * hop, 1),
                _ => AxisRelation.Unknown($"The frames of {_o.Subsampling} are not stated."),
            };
        }
    }

    /// <summary>Log-mel features <c>[frames, bins]</c> of a waveform, each bin normalized over the utterance unless
    /// <see cref="ConformerAsrConfiguration.FeatureNormalization"/> is <c>None</c>.</summary>
    public double[,] Features(IReadOnlyList<double> waveform)
    {
        if (_o.Subsampling == ConformerAsrSubsampling.RawWaveformStem)
        {
            // Moonshine reads the waveform itself: one channel of samples.
            var raw = new double[waveform.Count, 1];
            for (int i = 0; i < waveform.Count; i++) raw[i, 0] = waveform[i];
            return raw;
        }
        var waveformValues = new double[waveform.Count];
        for (int i = 0; i < waveformValues.Length; i++) waveformValues[i] = waveform[i];
        var samples = new Tensor<T>(ConversionsHelper.FromDoubles<T>(waveformValues), new[] { waveform.Count });
        var mel = _mel.Forward(samples);
        int frames = mel.Shape[0], bins = mel.Shape[1];
        var features = new double[frames, bins];
        // mel is row-major [frames, bins], the layout of features.
        var melValues = ConversionsHelper.ToDoubles<T>(mel.ToArray().AsSpan(0, frames * bins));
        if (_o.FeatureNormalization == ConformerAsrFeatureNormalization.None)
        {
            Buffer.BlockCopy(melValues, 0, features, 0, melValues.Length * sizeof(double));
            return features;
        }
        for (int b = 0; b < bins; b++)
        {
            double mean = 0, square = 0;
            for (int t = 0; t < frames; t++) mean += melValues[t * bins + b];
            mean /= frames;
            for (int t = 0; t < frames; t++) { double v = melValues[t * bins + b] - mean; square += v * v; }
            double std = Math.Sqrt(square / frames);
            for (int t = 0; t < frames; t++) features[t, b] = std > 1e-8 ? (melValues[t * bins + b] - mean) / std : 0.0;
        }
        return features;
    }

    /// <summary>The features of <see cref="Features(IReadOnlyList{double})"/> computed in T on whole tensors: log-mel
    /// <c>[frames, bins]</c> of a waveform <c>[samples]</c>, each bin normalized over the utterance unless
    /// <see cref="ConformerAsrConfiguration.FeatureNormalization"/> is <c>None</c> (a bin whose deviation is at most
    /// 1e-8 becomes zero).</summary>
    public Tensor<T> FeatureTensor(Tensor<T> waveform)
    {
        var samples = waveform.Reshape(new[] { waveform.Length });
        if (_o.Subsampling == ConformerAsrSubsampling.RawWaveformStem) return samples.Reshape(new[] { waveform.Length, 1 });
        var mel = _mel.Forward(samples);
        if (_o.FeatureNormalization == ConformerAsrFeatureNormalization.None) return mel;
        return NormalizePerBin(_engine, mel);
    }

    /// <summary>The features of <see cref="Features(IReadOnlyList{double})"/> computed on a whole waveform tensor.</summary>
    public Tensor<T> Features(Tensor<T> waveform) => FeatureTensor(waveform);

    /// <summary>Normalize each feature bin over time using double mean and variance reductions.
    /// Bins with population deviation at most 1e-8 become zero.</summary>
    internal static Tensor<T> NormalizePerBin(IEngine engine, Tensor<T> mel)
    {
        int frames = mel.Shape[0], bins = mel.Shape[1];
        var melContig = mel.Contiguous();
        var mean = engine.TensorBroadcastTo(engine.ReduceSum(engine.TensorDivideScalar(melContig, NumOps.FromDouble(frames)), new[] { 0 }, true), new[] { frames, bins });
        var centered = engine.TensorSubtract(melContig, mean);
        var scaled = engine.TensorDivideScalar(centered, NumOps.FromDouble(Math.Sqrt(frames)));
        var std = engine.TensorSqrt(engine.ReduceSum(engine.TensorSquare(scaled), new[] { 0 }, true));
        var spread = engine.TensorBroadcastTo(std, new[] { frames, bins });
        var usable = engine.TensorGreaterThan(spread, NumOps.FromDouble(1e-8));
        var zeros = new Tensor<T>(new[] { frames, bins });
        return engine.TensorWhere(usable, engine.TensorDivide(centered, spread), zeros);
    }

    /// <summary>SpecAugment (Park et al. 2019, section 2) as the Conformer paper sets it (section 3.1): frequency masks of
    /// width up to F and time masks of length up to a ratio of the utterance, set to zero (the normalized mean).</summary>
    public double[,] SpecAugment(double[,] features, Random random)
    {
        int frames = features.GetLength(0), bins = features.GetLength(1);
        var masked = (double[,])features.Clone();
        for (int m = 0; m < _o.FrequencyMasks; m++)
        {
            int width = random.Next(Math.Min(_o.FrequencyMaskWidth, bins) + 1), start = random.Next(Math.Max(1, bins - width + 1));
            for (int t = 0; t < frames; t++)
                for (int b = start; b < Math.Min(bins, start + width); b++) masked[t, b] = 0.0;
        }
        int maxLength = (int)(_o.TimeMaskRatio * frames);
        for (int m = 0; m < _o.TimeMasks && maxLength > 0; m++)
        {
            int length = random.Next(maxLength + 1), start = random.Next(Math.Max(1, frames - length + 1));
            for (int t = start; t < Math.Min(frames, start + length); t++)
                for (int b = 0; b < bins; b++) masked[t, b] = 0.0;
        }
        return masked;
    }

    /// <summary>
    /// SpecAugment (Park et al. 2019, section 2) computed on a feature tensor using compiled step random masking.
    /// Frequency masks of width up to F and time masks of length up to a ratio of the utterance are zeroed.
    /// </summary>
    public Tensor<T> SpecAugment(Tensor<T> features, Random random)
    {
        int frames = features.Shape[0], bins = features.Shape[1];
        if (_o.FrequencyMasks <= 0 && (_o.TimeMasks <= 0 || (int)(_o.TimeMaskRatio * frames) <= 0))
            return features;

        var mask = AiDotNet.Training.CompiledStepRandom<T>.Draw(new[] { frames, bins }, tensor =>
        {
            var span = tensor.Data.Span;
            span.Fill(NumOps.One);
            for (int m = 0; m < _o.FrequencyMasks; m++)
            {
                int width = random.Next(Math.Min(_o.FrequencyMaskWidth, bins) + 1), start = random.Next(Math.Max(1, bins - width + 1));
                int end = Math.Min(bins, start + width);
                for (int t = 0; t < frames; t++)
                {
                    int offset = t * bins;
                    for (int b = start; b < end; b++) span[offset + b] = NumOps.Zero;
                }
            }
            int maxLength = (int)(_o.TimeMaskRatio * frames);
            for (int m = 0; m < _o.TimeMasks && maxLength > 0; m++)
            {
                int length = random.Next(maxLength + 1), start = random.Next(Math.Max(1, frames - length + 1));
                int end = Math.Min(frames, start + length);
                for (int t = start; t < end; t++)
                {
                    int offset = t * bins;
                    for (int b = 0; b < bins; b++) span[offset + b] = NumOps.Zero;
                }
            }
        });
        return _engine.TensorMultiply(features, mask);
    }

    /// <summary>The encoder output <c>[L, EncoderDim]</c> of features <c>[frames, bins]</c>.</summary>
    public Tensor<T> Encode(double[,] features, bool training) => EncodeWithIntermediates(features, training).Output;

    /// <summary>The encoder output <c>[L, EncoderDim]</c> of a feature tensor <c>[frames, bins]</c>, on the gradient tape:
    /// a modality adapter reads another encoder's output this way.</summary>
    public Tensor<T> Encode(Tensor<T> features, bool training) => EncodeWithIntermediates(features, training).Output;

    /// <summary>The encoder output and the CTC logits of each intermediate CTC layer, in order.</summary>
    public (Tensor<T> Output, List<Tensor<T>> IntermediateLogits) EncodeWithIntermediates(double[,] features, bool training)
    {
        int frames = features.GetLength(0), bins = features.GetLength(1);
        var flat = new double[frames * bins];
        Buffer.BlockCopy(features, 0, flat, 0, flat.Length * sizeof(double));
        var tensor = new Tensor<T>(ConversionsHelper.FromDoubles<T>(flat), new[] { frames, bins });
        return EncodeWithIntermediates(tensor, training);
    }

    /// <summary>The encoder output and the CTC logits of each intermediate CTC layer for features <c>[frames, bins]</c>.</summary>
    public (Tensor<T> Output, List<Tensor<T>> IntermediateLogits) EncodeWithIntermediates(Tensor<T> features, bool training)
    {
        var intermediates = new List<Tensor<T>>();
        int frames = features.Shape[0], bins = features.Shape[1], d = _o.EncoderDim;
        Tensor<T> h;
        int length;
        if (InputProjection is null)
        {
            var wave = _engine.Reshape(_engine.TensorSlice(features, new[] { 0, 0 }, new[] { frames, 1 }), new[] { 1, 1, frames });
            var y = StemConvs[0].Forward(wave);
            // Group normalization reads rank 4 as [batch, channels, height, width].
            if (StemNorm is not null) y = _engine.Reshape(StemNorm.Forward(_engine.Reshape(y, new[] { 1, y.Shape[1], y.Shape[2], 1 })), new[] { 1, y.Shape[1], y.Shape[2] });
            for (int i = 1; i < StemConvs.Count; i++) y = StemConvs[i].Forward(y);
            length = y.Shape[2];
            if (length <= 0) throw new ArgumentException("The audio is too short for the convolution stem.");
            h = _engine.Reshape(_engine.TensorPermute(y, new[] { 0, 2, 1 }), new[] { length, d });
        }
        else
        {
            var mel = _engine.Reshape(features, new[] { 1, 1, frames, bins });
            Tensor<T> x;
            if (VggConvs.Count > 0)
            {
                x = mel;
                for (int i = 0; i < VggConvs.Count; i++)
                {
                    x = VggConvs[i].Forward(x);
                    x = _engine.ReLU(_engine.TensorPermute(VggNorms[i].Forward(_engine.TensorPermute(x, new[] { 0, 2, 3, 1 })), new[] { 0, 3, 1, 2 }));
                    if (i % 2 == 1) x = _engine.MaxPool2D(x, 2, 2);
                }
            }
            else x = _engine.ReLU((FirstConv ?? throw new InvalidOperationException("No convolution front end.")).Forward(CausalPad(mel)));
            if (SecondConv is not null) x = _engine.ReLU(SecondConv.Forward(x));
            foreach (var stage in DepthwiseStages) x = stage.Forward(CausalPad(x));
            length = x.Shape[2];
            if (length <= 0) throw new ArgumentException("The audio is too short for the convolution subsampling.");
            var steps = _engine.Reshape(_engine.TensorPermute(x, new[] { 0, 2, 1, 3 }), new[] { length, _channels * _subsampledBins });
            h = InputProjection.Forward(steps);
        }
        if (!_o.NoPositions && ((_o.Block == ConformerAsrBlock.Transformer && _o.RopeTheta <= 0) || _o.AbsolutePositions)) h = _engine.TensorAdd(_engine.TensorMultiplyScalar(h, NumOps.FromDouble(Math.Sqrt(d))), Positions(length, d));
        if (_o.RelativePositions && _o.ScaleInput) h = _engine.TensorMultiplyScalar(h, NumOps.FromDouble(Math.Sqrt(d)));
        if (InputDropout is not null)
        {
            InputDropout.SetTrainingMode(training);
            h = InputDropout.Forward(h);
        }
        int count = Math.Max(Blocks.Count, Math.Max(BranchBlocks.Count, TransformerBlocks.Count));
        for (int i = 0; i < count; i++)
        {
            if (Blocks.Count > 0)
            {
                Blocks[i].SetTrainingMode(training);
                h = Blocks[i].Forward(h);
            }
            else if (TransformerBlocks.Count > 0) h = TransformerBlocks[i].Forward(_engine, h);
            else h = BranchBlocks[i].Forward(_engine, h);
            if (Array.IndexOf(_o.IntermediateCtcLayers, i + 1) < 0) continue;
            // Self-conditioned CTC (Equations 6, 7 and 9): the shared norm and CTC layer give Z_l, fed back through a shared
            // linear layer; InterCTC (Lee and Watanabe 2021, Equation 13) only reads the prediction.
            var normed = CtcNorm is not null ? CtcNorm.Forward(h) : h;
            var logits = CtcLogitsOfNormed(normed);
            intermediates.Add(logits);
            if (_o.SelfConditioning && Conditioning is not null)
                h = _engine.TensorAdd(normed, Conditioning.Forward(_engine.Softmax(logits, axis: -1)));
        }
        return (h, intermediates);
    }

    // Absolute sinusoidal positions [L, D] (Vaswani et al. 2017).
    private Tensor<T> Positions(int length, int d)
    {
        var values = new double[length * d];
        for (int t = 0; t < length; t++)
            for (int i = 0; i < d; i += 2)
            {
                double angle = t / Math.Pow(10000.0, (double)i / d);
                values[t * d + i] = Math.Sin(angle);
                if (i + 1 < d) values[t * d + i + 1] = Math.Cos(angle);
            }
        return new Tensor<T>(ConversionsHelper.FromDoubles<T>(values), new[] { length, d });
    }

    private Tensor<T> CtcLogitsOfNormed(Tensor<T> normed) =>
        (CtcHead ?? throw new InvalidOperationException("This network decodes with a transducer.")).Forward(normed);

    /// <summary>The CTC logits <c>[L, VocabSize]</c>.</summary>
    public Tensor<T> CtcLogits(Tensor<T> encoded) => CtcLogitsOfNormed(CtcNorm is not null ? CtcNorm.Forward(encoded) : encoded);

    /// <summary>The CTC loss of labels for CTC logits <c>[L, VocabSize]</c>.</summary>
    public Tensor<T> CtcLoss(Tensor<T> logits, int[] labels) =>
        _engine.TensorCTCLoss(_engine.Reshape(_engine.TensorLogSoftmax(logits, axis: -1), new[] { logits.Shape[0], 1, _vocabSize }),
            new Tensor<int>(labels, new[] { labels.Length }), new[] { logits.Shape[0] }, new[] { labels.Length }, 0);

    /// <summary>
    /// The CTC training loss of an utterance given a feature tensor: the final layer's CTC loss, mixed with the mean intermediate CTC loss as
    /// L = (1 - w) L_CTC + w L_inter when intermediate layers are configured (InterCTC Equation 14; self-conditioned CTC
    /// Equations 11 and 12).
    /// </summary>
    public Tensor<T> CtcTrainingLoss(Tensor<T> features, int[] labels, bool training)
    {
        var (output, intermediates) = EncodeWithIntermediates(features, training);
        return ComputeCtcTrainingLoss(output, intermediates, labels);
    }

    /// <summary>
    /// The CTC training loss of an utterance given host features: delegates to <see cref="EncodeWithIntermediates(double[,], bool)"/>.
    /// </summary>
    public Tensor<T> CtcTrainingLoss(double[,] features, int[] labels, bool training)
    {
        var (output, intermediates) = EncodeWithIntermediates(features, training);
        return ComputeCtcTrainingLoss(output, intermediates, labels);
    }

    private Tensor<T> ComputeCtcTrainingLoss(Tensor<T> output, List<Tensor<T>> intermediates, int[] labels)
    {
        if (_o.Decoder == ConformerAsrDecoder.Attention) return AttentionLoss(output, labels);
        var loss = CtcLoss(CtcLogits(output), labels);
        // Hybrid CTC/attention (Watanabe et al. 2017, Equation 13): L = w L_CTC + (1 - w) L_attention.
        if (DecoderBlocks.Count > 0)
            loss = _engine.TensorAdd(_engine.TensorMultiplyScalar(loss, NumOps.FromDouble(_o.CtcWeight)),
                _engine.TensorMultiplyScalar(AttentionLoss(output, labels), NumOps.FromDouble(1 - _o.CtcWeight)));
        if (intermediates.Count == 0) return loss;
        Tensor<T>? inter = null;
        foreach (var logits in intermediates)
        {
            var term = CtcLoss(logits, labels);
            inter = inter is null ? term : _engine.TensorAdd(inter, term);
        }
        double w = _o.IntermediateCtcWeight;
        return _engine.TensorAdd(_engine.TensorMultiplyScalar(loss, NumOps.FromDouble(1 - w)),
            _engine.TensorMultiplyScalar(inter ?? loss, NumOps.FromDouble(w / intermediates.Count)));
    }


    /// <summary>The prediction network's output <c>[U + 1, PredictionDim]</c> for the label history: the blank, then each
    /// label.</summary>
    public Tensor<T> Predict(IReadOnlyList<int> labels)
    {
        var embedding = Embedding ?? throw new InvalidOperationException("This network decodes with CTC.");
        var history = new Tensor<T>(new[] { 1, labels.Count + 1 });
        var historyValues = new double[labels.Count + 1];
        for (int u = 0; u < labels.Count; u++) historyValues[u + 1] = labels[u];
        ConversionsHelper.FromDoubles<T>(historyValues, history.AsWritableSpan());
        var g = embedding.Forward(history);                                                                // [1, U+1, P]
        foreach (var lstm in PredictionLstms) g = lstm.Forward(g);
        return _engine.Reshape(g, new[] { labels.Count + 1, _o.PredictionDim });
    }

    /// <summary>The joint network's log-probabilities <c>[T, U + 1, VocabSize]</c>:
    /// log softmax(W tanh(W_enc f_t + W_pred g_u)) (Graves 2012, section 2, with the additive joint of He et al. 2019).</summary>
    public Tensor<T> Joint(Tensor<T> encoded, Tensor<T> predicted)
    {
        if (JointEncoder is null || JointPrediction is null || JointOutput is null) throw new InvalidOperationException("This network decodes with CTC.");
        int frames = encoded.Shape[0], width = predicted.Shape[0], j = _o.JointDim;
        var f = _engine.Reshape(JointEncoder.Forward(encoded), new[] { frames, 1, j });
        var g = _engine.Reshape(JointPrediction.Forward(predicted), new[] { 1, width, j });
        var hidden = _engine.Tanh(_engine.TensorAdd(_engine.TensorBroadcastTo(f, new[] { frames, width, j }), _engine.TensorBroadcastTo(g, new[] { frames, width, j })));
        var logits = _engine.Reshape(JointOutput.Forward(_engine.Reshape(hidden, new[] { frames * width, j })), new[] { frames, width, _vocabSize + (_o.Decoder == ConformerAsrDecoder.TokenAndDuration ? _o.Durations.Length : 0) });
        if (_o.Decoder != ConformerAsrDecoder.TokenAndDuration) return _engine.TensorLogSoftmax(logits, axis: -1);
        // The token and duration distributions are normalized separately (Xu et al. 2023, section 3).
        int v = _vocabSize, n = _o.Durations.Length;
        var tokens = _engine.TensorLogSoftmax(_engine.TensorSlice(logits, new[] { 0, 0, 0 }, new[] { frames, width, v }), axis: -1);
        var lengths = _engine.TensorLogSoftmax(_engine.TensorSlice(logits, new[] { 0, 0, v }, new[] { frames, width, n }), axis: -1);
        return _engine.TensorConcatenate(new[] { tokens, lengths }, 2);
    }

    /// <summary>The transducer loss of a label sequence for an encoded utterance.</summary>
    public Tensor<T> TransducerLoss(Tensor<T> encoded, IReadOnlyList<int> labels) => _o.Decoder == ConformerAsrDecoder.TokenAndDuration
        ? Foundations.TransducerLoss.ComputeTokenAndDuration(_engine, Joint(encoded, Predict(labels)), _vocabSize, _o.Durations, labels, blank: 0)
        : Foundations.TransducerLoss.Compute(_engine, Joint(encoded, Predict(labels)), labels, blank: 0, _o.FastEmitLambda);

    /// <summary>Greedy transducer decoding: at each frame emit the most likely symbol until it is the blank (at most
    /// <paramref name="maxSymbolsPerFrame"/> labels per frame).</summary>
    public List<int> GreedyTransducer(Tensor<T> encoded, int maxSymbolsPerFrame = 10) => GreedyTransducer(encoded, out _, maxSymbolsPerFrame);

    /// <summary>Greedy transducer decoding with the mean probability the joint network gave the emitted labels as
    /// <paramref name="confidence"/> (0 when nothing is emitted).</summary>
    public List<int> GreedyTransducer(Tensor<T> encoded, out double confidence, int maxSymbolsPerFrame = 10)
    {
        // The log-probabilities [1, 1, VocabSize] each label was chosen from. The most likely symbol is the one emitted.
        var choices = new List<Tensor<T>>();
        var labels = _o.Decoder == ConformerAsrDecoder.TokenAndDuration
            ? GreedyTokenAndDuration(encoded, maxSymbolsPerFrame, choices)
            : GreedyLabels(encoded, maxSymbolsPerFrame, choices);
        confidence = MeanProbability(_engine, choices);
        return labels;
    }

    /// <summary>The log-probability <c>[1, 1, 1]</c> of the most likely symbol in <c>[1, 1, symbols]</c>, which is all that
    /// <see cref="MeanProbability"/> needs of a step.</summary>
    internal static Tensor<T> Chosen(IEngine engine, Tensor<T> logProbabilities) => engine.ReduceMax(logProbabilities, new[] { 2 }, keepDims: true);

    /// <summary>The mean probability of greedily chosen symbols, each given by <see cref="Chosen"/> (0 without any).</summary>
    internal static double MeanProbability(IEngine engine, List<Tensor<T>> choices) => choices.Count == 0 ? 0.0 : NumOps.ToDouble(engine.ReduceMean(
        engine.TensorExp(engine.TensorConcatenate(choices.ToArray(), 0)),
        new[] { 0, 1, 2 }, keepDims: false).ToArray()[0]);

    private List<int> GreedyLabels(Tensor<T> encoded, int maxSymbolsPerFrame, List<Tensor<T>> choices)
    {
        var labels = new List<int>();
        int frames = encoded.Shape[0], d = encoded.Shape[1];
        for (int t = 0; t < frames; t++)
        {
            var frame = _engine.TensorSlice(encoded, new[] { t, 0 }, new[] { 1, d });
            for (int s = 0; s < maxSymbolsPerFrame; s++)
            {
                var g = Predict(labels);
                var last = _engine.TensorSlice(g, new[] { labels.Count, 0 }, new[] { 1, _o.PredictionDim });
                var symbols = _engine.TensorSlice(Joint(frame, last), new[] { 0, 0, 0 }, new[] { 1, 1, _vocabSize });
                int best = AudioEngineOps.FirstArgMaxSequential(_engine, symbols);
                if (best == 0) break;
                labels.Add(best);
                choices.Add(Chosen(_engine, symbols));
            }
        }
        return labels;
    }

    // TDT greedy decoding (Xu et al. 2023, Algorithm 1): the most likely token and duration at the current frame; a token
    // is emitted and the frame advances by the duration (a blank advances at least one frame).
    private List<int> GreedyTokenAndDuration(Tensor<T> encoded, int maxSymbolsPerFrame, List<Tensor<T>> choices)
    {
        var labels = new List<int>();
        int frames = encoded.Shape[0], d = encoded.Shape[1], v = _vocabSize, symbols = 0;
        for (int t = 0; t < frames;)
        {
            var g = Predict(labels);
            var last = _engine.TensorSlice(g, new[] { labels.Count, 0 }, new[] { 1, _o.PredictionDim });
            var logProbs = Joint(_engine.TensorSlice(encoded, new[] { t, 0 }, new[] { 1, d }), last);
            var tokens = _engine.TensorSlice(logProbs, new[] { 0, 0, 0 }, new[] { 1, 1, v });
            int token = AudioEngineOps.FirstArgMaxSequential(_engine, tokens);
            int duration = AudioEngineOps.FirstArgMaxSequential(_engine, _engine.TensorSlice(logProbs, new[] { 0, 0, v }, new[] { 1, 1, _o.Durations.Length }));
            int step = _o.Durations[duration];
            if (token != 0) { labels.Add(token); symbols++; choices.Add(Chosen(_engine, tokens)); }
            if (token == 0 || step > 0 || symbols >= maxSymbolsPerFrame) { t += Math.Max(step, 1); symbols = 0; }
        }
        return labels;
    }

    /// <summary>Greedy CTC decoding: the most likely symbol per frame, repeats merged and blanks removed.</summary>
    public static List<int> GreedyCtc(Tensor<T> logits)
    {
        var labels = new List<int>();
        int frames = logits.Shape[0], previous = -1;
        Tensor<int> bestIds;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            bestIds = AiDotNetEngine.Current.TensorArgMax(logits, axis: 1);
        var span = (bestIds.IsContiguous ? bestIds : bestIds.Contiguous()).AsSpan();
        for (int t = 0; t < frames; t++)
        {
            int best = span[t];
            if (best != previous && best != 0) labels.Add(best);
            previous = best;
        }
        return labels;
    }
}

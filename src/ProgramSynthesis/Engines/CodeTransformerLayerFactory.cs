using AiDotNet.ActivationFunctions;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.ProgramSynthesis.Models;

namespace AiDotNet.ProgramSynthesis.Engines;

internal static class CodeTransformerLayerFactory
{
    internal static void AddEmbeddingAndPosition<T>(IList<ILayer<T>> layers, CodeSynthesisArchitecture<T> architecture)
    {
        layers.Add(new EmbeddingLayer<T>(
            vocabularySize: architecture.VocabularySize,
            embeddingDimension: architecture.ModelDimension));

        if (architecture.UsePositionalEncoding)
        {
            layers.Add(new PositionalEncodingLayer<T>(architecture.MaxSequenceLength, architecture.ModelDimension));
        }

        AddDropoutIfEnabled(layers, architecture);
    }

    internal static void AddEncoderBlocks<T>(IList<ILayer<T>> layers, CodeSynthesisArchitecture<T> architecture)
    {
        // BERT-class encoder (Devlin et al. 2018; CodeBERT, Feng et al. 2020): each
        // layer is a RESIDUAL Transformer encoder block — multi-head self-attention
        // with a residual skip + LayerNorm, then a position-wise GELU feed-forward
        // with a residual skip + LayerNorm (Vaswani et al. 2017, §3). The previous
        // hand-stacked MHA→LN→FFN→LN sequence had NO residual connections, so
        // gradients could not flow through the depth and Training_ShouldReduceLoss
        // failed (loss flat / drifting up). TransformerEncoderBlock implements the
        // skip connections; GELU keeps the FFN faithful to BERT/CodeBERT.
        for (int i = 0; i < architecture.NumEncoderLayers; i++)
        {
            layers.Add(new TransformerEncoderBlock<T>(
                hiddenSize: architecture.ModelDimension,
                numHeads: architecture.NumHeads,
                ffnDim: architecture.FeedForwardDimension,
                dropoutRate: architecture.DropoutRate,
                ffnActivation: new GELUActivation<T>()));
        }

        // Final LayerNorm after the Pre-LN encoder stack (GPT-2 / Pre-LN standard;
        // BERT applies it before the output head too). TransformerEncoderBlock is
        // Pre-LN — each sublayer adds to the residual stream WITHOUT normalizing it
        // — so the residual magnitude grows with depth and, as training enlarges
        // the sublayer outputs, with iterations. Without a final LayerNorm the
        // unnormalized residual feeds the output projection and the logits (and the
        // training loss) blow up: diagnosed activations growing ~400x over 100
        // iterations to NaN while the weights stayed bounded (max ~1.0). This LN
        // bounds the output and keeps training stable.
        layers.Add(new LayerNormalizationLayer<T>(architecture.ModelDimension));
    }

    internal static void AddDecoderBlocks<T>(IList<ILayer<T>> layers, CodeSynthesisArchitecture<T> architecture)
    {
        // T5 decoder (Raffel et al. 2020; CodeT5, Wang et al. 2021): each layer is a pre-LN residual block,
        //   a = x + SelfAttention(LN(x))          causal: position i sees decoder positions <= i
        //   b = a + CrossAttention(LN(a), memory) queries from the decoder, keys/values from the encoder output
        //   z = b + FFN(LN(b))
        // then a final LayerNorm before the LM head. The blocks get the encoder output as their second input
        // from CodeModelBase's encoder-decoder walk. The previous stack (MHA -> LN -> MHA -> LN -> FFN -> LN)
        // had no residual connections and its "cross" attention was a second self-attention, so two convex
        // mixes in a row erased which token sat where: every position gave the same logits (#3009).
        for (int i = 0; i < architecture.NumDecoderLayers; i++)
        {
            var block = new TransformerDecoderBlock<T>(
                hiddenSize: architecture.ModelDimension,
                numHeads: architecture.NumHeads,
                ffnDim: architecture.FeedForwardDimension,
                dropoutRate: architecture.DropoutRate,
                ffnActivation: new GELUActivation<T>());
            if (block.SelfAttentionLayer is MultiHeadAttentionLayer<T> selfAttention)
            {
                selfAttention.UseCausalMask = true;
            }

            layers.Add(block);
        }

        if (architecture.NumDecoderLayers > 0)
        {
            layers.Add(new LayerNormalizationLayer<T>(architecture.ModelDimension));
        }
    }

    internal static void AddOutputProjection<T>(IList<ILayer<T>> layers, CodeSynthesisArchitecture<T> architecture)
    {
        layers.Add(new DenseLayer<T>(
            outputSize: architecture.VocabularySize,
            activationFunction: new IdentityActivation<T>()));
    }

    private static void AddDropoutIfEnabled<T>(IList<ILayer<T>> layers, CodeSynthesisArchitecture<T> architecture)
    {
        if (architecture.DropoutRate > 0)
        {
            layers.Add(new DropoutLayer<T>(architecture.DropoutRate));
        }
    }
}


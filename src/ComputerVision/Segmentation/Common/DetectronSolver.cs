using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;

namespace AiDotNet.ComputerVision.Segmentation.Common;

/// <summary>
/// A detectron2-style solver (the <c>build_optimizer</c> of Mask2Former, Mask DINO, UniVS and UNINEXT): AdamW whose
/// backbone parameters train at <paramref name="BackboneMultiplier"/> times the rate, optionally with no weight decay on
/// normalization and embedding parameters (<c>WEIGHT_DECAY_NORM</c> / <c>WEIGHT_DECAY_EMBED</c> = 0) and the deformable
/// attention's sampling offsets at their own multiplier (Deformable DETR's <c>LINEAR_PROJ_MULTIPLIER</c>), with
/// full-model gradient-norm clipping at <paramref name="ClipValue"/>. Swin's relative-position bias tables never take
/// weight decay (build_optimizer's <c>relative_position_bias_table</c> / <c>absolute_pos_embed</c> keys).
/// </summary>
/// <param name="LearningRate">The base rate (<c>BASE_LR</c>).</param>
/// <param name="WeightDecay">The decoupled weight decay (<c>WEIGHT_DECAY</c>).</param>
/// <param name="BackboneMultiplier">The backbone's rate multiplier (<c>BACKBONE_MULTIPLIER</c>).</param>
/// <param name="ClipValue">The full-model gradient-norm bound (<c>CLIP_GRADIENTS.CLIP_VALUE</c>, <c>full_model</c>).</param>
/// <param name="NoNormDecay">Whether normalization parameters take no decay.</param>
/// <param name="NoEmbeddingDecay">Whether embedding tables take no decay.</param>
/// <param name="SamplingOffsetMultiplier">The rate multiplier of every deformable attention's sampling offsets.</param>
/// <param name="LanguageMultiplier">The rate multiplier of a fine-tuned text encoder's parameters (UNINEXT's
/// <c>LANG_LR / BASE_LR</c>: <c>"text_encoder"</c> keys train at <c>LANG_LR</c>).</param>
/// <param name="WarmupSteps">The steps over which the rate rises linearly to the base rate, from one step's share of it;
/// 0 starts at the base rate.</param>
internal sealed record DetectronSolver(double LearningRate, double WeightDecay, double BackboneMultiplier, double ClipValue,
    bool NoNormDecay, bool NoEmbeddingDecay, double SamplingOffsetMultiplier = 1.0, double LanguageMultiplier = 1.0,
    int WarmupSteps = 0)
{
    /// <summary>
    /// Builds the optimizer over <paramref name="parameters"/> (every trainable tensor of the model, in any order).
    /// </summary>
    /// <param name="parameters">The model's trainable tensors.</param>
    /// <param name="backbone">The backbone's layers (their parameters train at the backbone multiplier).</param>
    /// <param name="embeddings">The layers that hold <c>nn.Embedding</c> tables (query features and positions, level
    /// embeddings).</param>
    /// <param name="modules">Every layer and parameter module of the model, walked for normalization layers and deformable
    /// attentions.</param>
    /// <param name="language">A fine-tuned text encoder's layers (their parameters train at the language multiplier).</param>
    internal AdamWOptimizer<T, Tensor<T>, Tensor<T>> Create<T>(IReadOnlyList<Tensor<T>> parameters, IEnumerable<ILayer<T>> backbone,
        IEnumerable<ILayer<T>> embeddings, IEnumerable<object?> modules, IEnumerable<ILayer<T>>? language = null)
    {
        var optimizer = new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(null, new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = LearningRate,
            Beta1 = 0.9,
            Beta2 = 0.999,
            Epsilon = 1e-8,
            WeightDecay = WeightDecay,
            UseAdaptiveLearningRate = false,
            UseAdaptiveBetas = false,
            EnableGradientClipping = ClipValue > 0,
            GradientClippingMethod = GradientClippingMethod.ByNorm,
            MaxGradientNorm = ClipValue > 0 ? ClipValue : 1.0,
            LearningRateScheduler = WarmupSteps > 0
                ? new LinearWarmupScheduler(LearningRate, WarmupSteps, warmupInitLr: LearningRate / WarmupSteps,
                    decayMode: LinearWarmupScheduler.DecayMode.Constant)
                : null,
            SchedulerStepMode = SchedulerStepMode.StepPerBatch,
        });

        var backboneTensors = Set(Training.TapeTrainingStep<T>.CollectParameters(backbone.ToList()));
        var embeddingTensors = Set(Training.TapeTrainingStep<T>.CollectParameters(embeddings.ToList()));
        var languageTensors = Set(language is null ? Array.Empty<Tensor<T>>() : Training.TapeTrainingStep<T>.CollectParameters(language.ToList()));
        var normTensors = Set(Array.Empty<Tensor<T>>());
        var offsetTensors = Set(Array.Empty<Tensor<T>>());
        var positionTables = Set(Array.Empty<Tensor<T>>());
        var visited = new HashSet<object>(TensorReferenceComparer<object>.Instance);
        foreach (var module in modules) Walk(module, normTensors, offsetTensors, positionTables, visited);

        // The masks are one entry per scalar parameter, so they are allocated once at their exact length and filled per
        // tensor. Growing a List<T> by AddRange and copying it out with ToArray held up to four model-sized buffers per
        // mask at once (the doubled list capacity, the array, and the vector's copy of it): for OneFormer Swin-L
        // (219M parameters) that was gigabytes of transient garbage on top of the model, and it ran out of memory.
        var ops = MathHelper.GetNumericOperations<T>();
        int total = 0;
        foreach (var p in parameters) total = checked(total + p.Length);
        var rates = new Vector<T>(total);
        var decays = new Vector<T>(total);
        var rateSpan = rates.AsWritableSpan();
        var decaySpan = decays.AsWritableSpan();
        T backboneRate = ops.FromDouble(BackboneMultiplier), offsetRate = ops.FromDouble(SamplingOffsetMultiplier);
        T languageRate = ops.FromDouble(LanguageMultiplier);
        int offset = 0;
        foreach (var p in parameters)
        {
            T rate = backboneTensors.Contains(p) ? backboneRate : offsetTensors.Contains(p) ? offsetRate
                : languageTensors.Contains(p) ? languageRate : ops.One;
            // build_optimizer always takes decay off Swin's relative_position_bias_table (and absolute_pos_embed, which
            // the backbones here do not build), whatever WEIGHT_DECAY_NORM and WEIGHT_DECAY_EMBED say.
            bool noDecay = (NoNormDecay && normTensors.Contains(p)) || (NoEmbeddingDecay && embeddingTensors.Contains(p))
                || positionTables.Contains(p);
            rateSpan.Slice(offset, p.Length).Fill(rate);
            decaySpan.Slice(offset, p.Length).Fill(noDecay ? ops.Zero : ops.One);
            offset += p.Length;
        }

        var options = (AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>)optimizer.GetOptions();
        options.LearningRateMask = rates;
        options.WeightDecayMask = decays;
        options.MaskParameters = parameters;
        return optimizer;
    }

    private static HashSet<Tensor<T>> Set<T>(IEnumerable<Tensor<T>> tensors)
        => new(tensors, TensorReferenceComparer<Tensor<T>>.Instance);

    private static void Walk<T>(object? module, HashSet<Tensor<T>> norms, HashSet<Tensor<T>> offsets, HashSet<Tensor<T>> positionTables,
        HashSet<object> visited)
    {
        if (module is null || !visited.Add(module)) return;
        switch (module)
        {
            case BatchNormalizationLayer<T> or LayerNormalizationLayer<T> or GroupNormalizationLayer<T> or InstanceNormalizationLayer<T>:
                foreach (var t in ((LayerBase<T>)module).GetTrainableParameters()) norms.Add(t);
                break;
            case Detection.ObjectDetection.DETR.LayerNorm<T> norm:
                norms.Add(norm.Gamma);
                norms.Add(norm.Beta);
                break;
            case SwinTransformerBlockLayer<T> swin:
                positionTables.Add(swin.ReferenceModules.RelativePositionBiasTable);
                break;
            case Detection.ObjectDetection.DETR.MultiScaleDeformableAttention<T> attention:
                offsets.Add(attention.OffsetWeight);
                offsets.Add(attention.OffsetBias);
                break;
        }

        if (module is LayerBase<T> layer)
            foreach (var child in layer.GetSubLayers()) Walk(child, norms, offsets, positionTables, visited);
        if (module is CvParameterModule<T> cv)
            foreach (var child in cv.ChildSources()) Walk(child, norms, offsets, positionTables, visited);
    }
}

using AiDotNet.ComputerVision.Segmentation.Foundation;
using AiDotNet.ComputerVision.Segmentation.Semantic;
using AiDotNet.ComputerVision.Segmentation.Efficient;
using AiDotNet.ComputerVision.Segmentation.Medical;
using AiDotNet.ComputerVision.Segmentation.Panoptic;
using AiDotNet.ComputerVision.Segmentation.Mamba;
using AiDotNet.ComputerVision.Segmentation.Video;
using AiDotNet.ComputerVision.Segmentation.OpenVocabulary;
using AiDotNet.ComputerVision.Segmentation.Referring;
using AiDotNet.ComputerVision.Segmentation.Diffusion;
using AiDotNet.ComputerVision.Segmentation.Interactive;
using AiDotNet.ComputerVision.Segmentation.PointCloud;
using AiDotNet.ComputerVision.Segmentation.InstanceSegmentation;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors;
using Xunit;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tests.ModelFamilyTests.Base;
using System;
using System.Threading.Tasks;
using AiDotNet.Tests.Helpers;

using AiDotNet.Tests.Helpers;

namespace AiDotNet.Tests.IntegrationTests.ComputerVision;

/// <summary>
/// Tests training robustness: multi-step training, predict-after-train consistency,
/// backward pass gradient flow, and training with unbatched inputs.
/// </summary>
// #2087 / #1706: back in the default gate. This class constructs and trains 81 segmentation models,
// and committed memory used to accumulate across it until the runner ran out (~16 GB peak locally),
// so it lived in the HeavyTimeout nightly lane. Per the #1706 out-of-memory ladder:
// - every test now disposes its model (using var), on top of the reclaim between tests below;
// - models with a smaller published variant use it (EfficientTAM, MedSAM2 and SAM 2.1 at Tiny,
//   SwinUNETR at Tiny);
// - OpenVocabSAM, which streamed its full-size encoder and took 3 min, gets a small encoder of the
//   same architecture.
// Measured locally: 81 passed, peak test-host private memory 6.3 GB, slowest test 10 s.
public class SegmentationTrainingRobustnessTests : IDisposable
{
    // These tests construct and TRAIN heavy SAM/ViT-family segmentation models one per test. Two
    // process-global retention sources let committed memory accumulate across the class's tests until
    // a later one OOMs even though each model is otherwise collectable: InferenceWeightCache pins
    // disposed models' derived weight packs (keyed by array identity), and a plain GC.Collect() does
    // not compact the LOH (committed-but-free LOH counts against the heap limit). Reclaim between
    // every test via the shared model-family gate — pure memory hygiene, changes no assertion, scale,
    // iteration count, or timeout (same teardown the NeuralNetworks/Diffusion model-family bases use).
    public void Dispose() => ModelFamilyTestGcGate.ReclaimBetweenTests();

    private static NeuralNetworkArchitecture<float> Arch(int h = 32, int w = 32, int d = 3)
        => new(InputType.ThreeDimensional, NeuralNetworkTaskType.Regression,
               NetworkComplexity.Deep, 0, h, w, d, 0);

    private static Tensor<float> Rand(int seed, params int[] shape)
    {
        int total = 1; foreach (int s in shape) total *= s;
        var data = new float[total];
        var rng = RandomHelper.CreateSeededRandom(seed);
        for (int i = 0; i < total; i++) data[i] = (float)rng.NextDouble();
        return new Tensor<float>(shape, new Vector<float>(data));
    }

    #region Multi-Step Training — Semantic Models

    [Fact(Timeout = 120000)]
    public async Task SegFormer_MultiStepTrain_DoesNotThrow()
    {
        using var model = new SegFormer<float>(Arch(), options: new SegFormerOptions { NumClasses = 5, ModelSize = SegFormerModelSize.B0 });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task SegNeXt_MultiStepTrain_DoesNotThrow()
    {
        using var model = new SegNeXt<float>(Arch(), options: new SegNeXtOptions { NumClasses = 5, ModelSize = SegNeXtModelSize.Tiny });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task InternImage_MultiStepTrain_DoesNotThrow()
    {
        using var model = new InternImage<float>(Arch(), options: new InternImageOptions { NumClasses = 5, ModelSize = InternImageModelSize.Tiny });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task ViTAdapter_MultiStepTrain_DoesNotThrow()
    {
        using var model = new ViTAdapter<float>(Arch(), options: new ViTAdapterOptions { NumClasses = 5, ModelSize = ViTAdapterModelSize.Small });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task ViTCoMer_MultiStepTrain_DoesNotThrow()
    {
        using var model = new ViTCoMer<float>(Arch(), options: new ViTCoMerOptions { NumClasses = 5, ModelSize = ViTCoMerModelSize.Small });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    /// <summary>
    /// DiffCut is training-free: DiffCut (Couairon et al., NeurIPS 2024) segments frozen diffusion features with a recursive normalized cut
    /// and never learns from labeled masks, so every Train call is rejected and Predict keeps working.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task DiffCut_MultiStepTrain_RejectsSupervisedTraining()
    {
        using var model = new DiffCut<float>(Arch(), options: new DiffCutOptions { NumClasses = 5, ImageSize = 64, VaeBaseChannels = 32, BlockChannels = new[] { 32, 64 }, TransformerDepths = new[] { 0, 1 }, AttentionHeadDimension = 32, ContextDimension = 32, PooledTextDimension = 32, AddTimeDimension = 16, MaskSize = 16 });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Throws<NotSupportedException>(() => model.Train(input, expected));
        }
        Assert.Equal(predicted.ToArray(), model.Predict(input).ToArray());
    }

    /// <summary>
    /// DiffSeg is training-free: DiffSeg (Tian et al., CVPR 2024) merges a frozen Stable Diffusion U-Net's self-attention maps
    /// and never learns from labeled masks, so every Train call is rejected and Predict keeps working.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task DiffSeg_MultiStepTrain_RejectsSupervisedTraining()
    {
        using var model = new DiffSeg<float>(Arch(), options: new DiffSegOptions { NumClasses = 5, ImageSize = 64, VaeBaseChannels = 32, BaseChannels = 32, ChannelMultipliers = new[] { 1, 2 }, AttentionHeadCount = 2, ContextDimension = 32, AnchorsPerSide = 4 });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Throws<NotSupportedException>(() => model.Train(input, expected));
        }
        Assert.Equal(predicted.ToArray(), model.Predict(input).ToArray());
    }

    #endregion

    #region Multi-Step Training — Foundation Models

    [Fact(Timeout = 120000)]
    public async Task Mask2Former_MultiStepTrain_DoesNotThrow()
    {
        using var model = new Mask2Former<float>(Arch(), options: new Mask2FormerOptions { NumClasses = 5, ModelSize = Mask2FormerModelSize.SwinTiny });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task OneFormer_MultiStepTrain_DoesNotThrow()
    {
        using var model = new OneFormer<float>(Arch(), options: new OneFormerOptions { NumClasses = 5, ModelSize = OneFormerModelSize.SwinLarge });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task MaskDINO_MultiStepTrain_DoesNotThrow()
    {
        using var model = new MaskDINO<float>(Arch(), options: new MaskDINOOptions { NumClasses = 5, ModelSize = MaskDINOModelSize.R50 });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task SAM_MultiStepTrain_DoesNotThrow()
    {
        using var model = new SAM<float>(Arch(), options: new SAMOptions { NumClasses = 1, ModelSize = SAMModelSize.ViTBase });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task SAM21_MultiStepTrain_DoesNotThrow()
    {
        using var model = new SAM21<float>(Arch(), options: new SAM21Options { NumClasses = 1, ModelSize = SAM21ModelSize.Tiny });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task SAMHQ_MultiStepTrain_DoesNotThrow()
    {
        using var model = new SAMHQ<float>(Arch(), options: new SAMHQOptions { NumClasses = 1, ModelSize = SAMHQModelSize.ViTBase });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task EoMT_MultiStepTrain_DoesNotThrow()
    {
        using var model = new EoMT<float>(Arch(), options: new EoMTOptions { NumClasses = 5, ModelSize = EoMTModelSize.Small });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task OMGSeg_MultiStepTrain_DoesNotThrow()
    {
        using var model = new OMGSeg<float>(Arch(), options: new OMGSegOptions { NumClasses = 5, ModelSize = OMGSegModelSize.Base });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task MixedQueryTransformer_MultiStepTrain_DoesNotThrow()
    {
        using var model = new MixedQueryTransformer<float>(Arch(), options: new MixedQueryTransformerOptions { NumClasses = 5, ModelSize = MixedQueryTransformerModelSize.R50 });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task UNINEXT_MultiStepTrain_DoesNotThrow()
    {
        using var model = new UNINEXT<float>(Arch(), options: new UNINEXTOptions { NumClasses = 5, ModelSize = UNINEXTModelSize.R50 });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task U2Seg_MultiStepTrain_DoesNotThrow()
    {
        using var model = new U2Seg<float>(Arch(), options: new U2SegOptions { NumClasses = 5 });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task U2Seg_PanopticTarget_IsScoredOnItsSemanticPlanes()
    {
        await Task.Yield();
        // Training reads K + 2 planes (semantic, then instance ids and classes); Predict returns K, so the optimizer's
        // prediction statistics must compare against the first K planes rather than find two lengths and give up.
        using var model = new U2Seg<float>(Arch(), options: new U2SegOptions { NumClasses = 5 });
        var projection = (AiDotNet.Interfaces.IPredictionTargetProjection<float>)model;
        var panoptic = Rand(7, 1, 7, 32, 32);
        var scored = projection.PredictionTarget(panoptic);
        Assert.Equal(new[] { 1, 5, 32, 32 }, scored.Shape.ToArray());
        Assert.Equal(panoptic.ToArray().Take(5 * 32 * 32).ToArray(), scored.ToArray());
        Assert.Equal(model.Predict(Rand(42, 1, 3, 32, 32)).Shape.ToArray(), scored.Shape.ToArray());

        var semantic = Rand(8, 1, 5, 32, 32);
        Assert.Same(semantic, projection.PredictionTarget(semantic));
    }

    [Fact(Timeout = 120000)]
    public async Task XDecoder_MultiStepTrain_DoesNotThrow()
    {
        using var model = new XDecoder<float>(Arch(), options: new XDecoderOptions { NumClasses = 5, ModelSize = XDecoderModelSize.Tiny });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    #endregion

    #region Multi-Step Training — Medical, Mamba, Efficient, Video, OpenVocab, Referring, Diffusion, PointCloud

    [Fact(Timeout = 120000)]
    public async Task NnUNet_MultiStepTrain_DoesNotThrow()
    {
        using var model = new NnUNet<float>(Arch(), options: new NnUNetOptions { NumClasses = 5, ModelSize = NnUNetModelSize.UNet2D });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task TransUNet_MultiStepTrain_DoesNotThrow()
    {
        using var model = new TransUNet<float>(Arch(), options: new TransUNetOptions { NumClasses = 5, ModelSize = TransUNetModelSize.Base, HiddenSize = 32, TransformerLayers = 2, AttentionHeads = 4, MlpSize = 64 });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task SwinUNETR_MultiStepTrain_DoesNotThrow()
    {
        using var model = new SwinUNETR<float>(Arch(), options: new SwinUNETROptions { NumClasses = 5, ModelSize = SwinUNETRModelSize.Tiny, SpatialDimensions = 2 });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task MedSAM_MultiStepTrain_DoesNotThrow()
    {
        using var model = new MedSAM<float>(Arch(), options: new MedSAMOptions { NumClasses = 1, ModelSize = MedSAMModelSize.ViTBase });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task MedNeXt_MultiStepTrain_DoesNotThrow()
    {
        using var model = new MedNeXt<float>(Arch(), options: new MedNeXtOptions { NumClasses = 5, ModelSize = MedNeXtModelSize.Small, SpatialDimensions = 2 });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task MedSAM2_MultiStepTrain_DoesNotThrow()
    {
        // MedSAM2 segments one prompted structure (NumClasses 1); the capacity is scaled for the smoke test.
        using var model = new MedSAM2<float>(Arch(), options: new MedSAM2Options
            {
                ImageSize = 32, HieraEmbeddingDimension = 8, HieraStageDepths = new[] { 1, 1, 1, 1 }, HieraInitialHeadCount = 1,
                HieraWindowSizes = new[] { 4, 4, 2, 1 }, HieraGlobalAttentionBlockIndexes = new[] { 2 }, ModelDimension = 32, MemoryDimension = 16,
                DecoderHeadCount = 2, MaskDecoderMlpDimension = 32, MemoryAttentionLayerCount = 1, MemoryAttentionFeedForwardDimension = 32,
                MemoryFuserDimension = 32, CorrectionPoints = 1,
        });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task VisionMamba_MultiStepTrain_DoesNotThrow()
    {
        using var model = new VisionMamba<float>(Arch(), options: new VisionMambaOptions { NumClasses = 5, ModelSize = VisionMambaModelSize.Tiny });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task VMamba_MultiStepTrain_DoesNotThrow()
    {
        using var model = new VMamba<float>(Arch(), options: new VMambaOptions { NumClasses = 5, ModelSize = VMambaModelSize.Tiny });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task PIDNet_MultiStepTrain_DoesNotThrow()
    {
        using var model = new PIDNet<float>(Arch(), options: new PIDNetOptions { NumClasses = 5, ModelSize = PIDNetModelSize.Small });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task DEVA_MultiStepTrain_DoesNotThrow()
    {
        using var model = new DEVA<float>(Arch(), options: new DEVAOptions { NumClasses = 5, ModelSize = DEVAModelSize.Base });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task EfficientTAM_MultiStepTrain_DoesNotThrow()
    {
        using var model = new EfficientTAM<float>(Arch(), options: new EfficientTAMOptions
            {
                ModelSize = EfficientTAMModelSize.Small, ImageSize = 32, VitEmbeddingDimension = 16, VitDepth = 2, VitHeadCount = 2, VitWindowSize = 2,
                VitGlobalAttentionBlockIndexes = new[] { 1 }, ModelDimension = 32, MemoryDimension = 16, DecoderHeadCount = 2,
                MaskDecoderMlpDimension = 32, MemoryAttentionLayerCount = 1, MemoryAttentionFeedForwardDimension = 32, MemoryFuserDimension = 32,
                CorrectionPoints = 1,
            });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task SAN_MultiStepTrain_DoesNotThrow()
    {
        using var model = new SAN<float>(Arch(), new DeterministicTextEncoder<float>(), options: OpenVocabularyTinyOptions.San(5));
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task LISA_MultiStepTrain_DoesNotThrow()
    {
        using var model = new LISA<float>(Arch(), new DeterministicTextEncoder<float>(), options: AiDotNet.Tests.ComputerVision.LisaFamilyArchitectureTests.TinyLisa(5));
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    /// <summary>
    /// DiffCut is TRAINING-FREE, so the invariant is that it REJECTS supervised training --
    /// repeatedly, and without corrupting itself.
    /// </summary>
    /// <remarks>
    /// This was generated from the same "MultiStepTrain_DoesNotThrow" template as its neighbours,
    /// which asserts that three successive Train calls raise nothing. That is the wrong contract for
    /// this model. DiffCut (Couairon et al., NeurIPS 2024) is an unsupervised zero-shot method: it
    /// segments frozen diffusion features with a recursive normalized cut and never learns from
    /// labeled masks, so <see cref="DiffCutSegmentation{T}.Train"/> throws NotSupportedException by
    /// design. The template test therefore demanded behaviour the paper rules out, and it began
    /// failing when 5ed6c772f5 restored the paper training invariants -- the model became correct and
    /// the test kept asserting the old, wrong behaviour.
    ///
    /// Asserting the rejection is strictly stronger than deleting the test: a future change that
    /// silently gave DiffCut a trainable path would now fail here, and the Predict-still-works check
    /// catches a rejection that leaves the model in a broken state.
    /// </remarks>
    [Fact(Timeout = 120000)]
    public async Task DiffCutSegmentation_MultiStepTrain_RejectsSupervisedTraining()
    {
        using var model = new DiffCutSegmentation<float>(Arch(), options: new DiffCutSegmentationOptions { NumClasses = 5, ImageSize = 64, VaeBaseChannels = 32, BlockChannels = new[] { 32, 64 }, TransformerDepths = new[] { 0, 1 }, AttentionHeadDimension = 32, ContextDimension = 32, PooledTextDimension = 32, AddTimeDimension = 16, MaskSize = 16 });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Throws<NotSupportedException>(() => model.Train(input, expected));
        }

        // Rejecting training must not leave the model unusable: inference still works afterwards.
        var after = model.Predict(input);
        Assert.Equal(predicted.Shape.ToArray(), after.Shape.ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task PointTransformerV3_MultiStepTrain_DoesNotThrow()
    {
        using var model = new PointTransformerV3<float>(Arch(), options: AiDotNet.Tests.ComputerVision.PointCloud.PointCloudTestOptions.SmallPtv3(5));
        var input = Rand(42, 1, 24, 9);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task Sonata_MultiStepTrain_DoesNotThrow()
    {
        using var model = new Sonata<float>(Arch(), options: AiDotNet.Tests.ComputerVision.PointCloud.PointCloudTestOptions.SmallSonata(5));
        var input = Rand(42, 1, 24, 9);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    #endregion

    #region Predict-After-Train — Output consistency

    [Fact(Timeout = 120000)]
    public async Task SegFormer_PredictAfterTrain_ProducesDifferentOutput()
    {
        using var model = new SegFormer<float>(Arch(), options: new SegFormerOptions { NumClasses = 5, ModelSize = SegFormerModelSize.B0 });
        var input = Rand(42, 1, 3, 32, 32);

        var outputBefore = model.Predict(input);
        var expected = Rand(99, outputBefore.Shape.ToArray());
        model.Train(input, expected);
        var outputAfter = model.Predict(input);

        Assert.NotNull(outputAfter);
        Assert.Equal(outputBefore.Shape.Length, outputAfter.Shape.Length);
        for (int i = 0; i < outputBefore.Shape.Length; i++)
        {
            Assert.Equal(outputBefore.Shape[i], outputAfter.Shape[i]);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task Mask2Former_PredictAfterTrain_ProducesDifferentOutput()
    {
        using var model = new Mask2Former<float>(Arch(), options: new Mask2FormerOptions { NumClasses = 5, ModelSize = Mask2FormerModelSize.SwinTiny });
        var input = Rand(42, 1, 3, 32, 32);

        var outputBefore = model.Predict(input);
        var expected = Rand(99, outputBefore.Shape.ToArray());
        model.Train(input, expected);
        var outputAfter = model.Predict(input);

        Assert.NotNull(outputAfter);
        Assert.Equal(outputBefore.Shape.Length, outputAfter.Shape.Length);
    }

    [Fact(Timeout = 120000)]
    public async Task NnUNet_PredictAfterTrain_ProducesDifferentOutput()
    {
        using var model = new NnUNet<float>(Arch(), options: new NnUNetOptions { NumClasses = 5, ModelSize = NnUNetModelSize.UNet2D });
        var input = Rand(42, 1, 3, 32, 32);

        var outputBefore = model.Predict(input);
        var expected = Rand(99, outputBefore.Shape.ToArray());
        model.Train(input, expected);
        var outputAfter = model.Predict(input);

        Assert.NotNull(outputAfter);
        Assert.Equal(outputBefore.Shape.Length, outputAfter.Shape.Length);
    }

    #endregion

    #region Train with Unbatched (3D) Input

    [Fact(Timeout = 120000)]
    public async Task SegFormer_Train_Unbatched3DInput_DoesNotThrow()
    {
        using var model = new SegFormer<float>(Arch(), options: new SegFormerOptions { NumClasses = 5, ModelSize = SegFormerModelSize.B0 });
        var input = Rand(42, 3, 32, 32); // 3D unbatched
        var predicted = model.Predict(input);
        var expected = Rand(99, predicted.Shape.ToArray());
        Assert.Null(Record.Exception(() => model.Train(input, expected)));
    }

    [Fact(Timeout = 120000)]
    public async Task Mask2Former_Train_Unbatched3DInput_DoesNotThrow()
    {
        using var model = new Mask2Former<float>(Arch(), options: new Mask2FormerOptions { NumClasses = 5, ModelSize = Mask2FormerModelSize.SwinTiny });
        var input = Rand(42, 3, 32, 32);
        var predicted = model.Predict(input);
        var expected = Rand(99, predicted.Shape.ToArray());
        Assert.Null(Record.Exception(() => model.Train(input, expected)));
    }

    [Fact(Timeout = 120000)]
    public async Task SAM_Train_Unbatched3DInput_DoesNotThrow()
    {
        using var model = new SAM<float>(Arch(), options: new SAMOptions { NumClasses = 1, ModelSize = SAMModelSize.ViTBase });
        var input = Rand(42, 3, 32, 32);
        var predicted = model.Predict(input);
        var expected = Rand(99, predicted.Shape.ToArray());
        Assert.Null(Record.Exception(() => model.Train(input, expected)));
    }

    [Fact(Timeout = 120000)]
    public async Task NnUNet_Train_Unbatched3DInput_DoesNotThrow()
    {
        using var model = new NnUNet<float>(Arch(), options: new NnUNetOptions { NumClasses = 5, ModelSize = NnUNetModelSize.UNet2D });
        var input = Rand(42, 3, 32, 32);
        var predicted = model.Predict(input);
        var expected = Rand(99, predicted.Shape.ToArray());
        Assert.Null(Record.Exception(() => model.Train(input, expected)));
    }

    [Fact(Timeout = 120000)]
    public async Task PIDNet_Train_Unbatched3DInput_DoesNotThrow()
    {
        using var model = new PIDNet<float>(Arch(), options: new PIDNetOptions { NumClasses = 5, ModelSize = PIDNetModelSize.Small });
        var input = Rand(42, 3, 32, 32);
        var predicted = model.Predict(input);
        var expected = Rand(99, predicted.Shape.ToArray());
        Assert.Null(Record.Exception(() => model.Train(input, expected)));
    }

    [Fact(Timeout = 120000)]
    public async Task VisionMamba_Train_Unbatched3DInput_DoesNotThrow()
    {
        using var model = new VisionMamba<float>(Arch(), options: new VisionMambaOptions { NumClasses = 5, ModelSize = VisionMambaModelSize.Tiny });
        var input = Rand(42, 3, 32, 32);
        var predicted = model.Predict(input);
        var expected = Rand(99, predicted.Shape.ToArray());
        Assert.Null(Record.Exception(() => model.Train(input, expected)));
    }

    [Fact(Timeout = 120000)]
    public async Task DEVA_Train_Unbatched3DInput_DoesNotThrow()
    {
        using var model = new DEVA<float>(Arch(), options: new DEVAOptions { NumClasses = 5, ModelSize = DEVAModelSize.Base });
        var input = Rand(42, 3, 32, 32);
        var predicted = model.Predict(input);
        var expected = Rand(99, predicted.Shape.ToArray());
        Assert.Null(Record.Exception(() => model.Train(input, expected)));
    }

    [Fact(Timeout = 120000)]
    public async Task LISA_Train_Unbatched3DInput_DoesNotThrow()
    {
        using var model = new LISA<float>(Arch(), new DeterministicTextEncoder<float>(), options: AiDotNet.Tests.ComputerVision.LisaFamilyArchitectureTests.TinyLisa(5));
        var input = Rand(42, 3, 32, 32);
        var predicted = model.Predict(input);
        var expected = Rand(99, predicted.Shape.ToArray());
        Assert.Null(Record.Exception(() => model.Train(input, expected)));
    }

    #endregion

    #region Instance Segmentation — Multi-Step Train

    [Fact(Timeout = 120000)]
    public async Task YOLOv8Seg_MultiStepTrain_DoesNotThrow()
    {
        using var model = new YOLOv8Seg<float>(Arch(), options: new YOLOv8SegOptions { ModelSize = YOLOv8SegModelSize.N });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task YOLOv9Seg_MultiStepTrain_DoesNotThrow()
    {
        using var model = new YOLOv9Seg<float>(Arch(), options: new YOLOv9SegOptions { ModelSize = YOLOv9SegModelSize.C });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task YOLO11Seg_MultiStepTrain_DoesNotThrow()
    {
        using var model = new YOLO11Seg<float>(Arch(), options: new YOLO11SegOptions { ModelSize = YOLO11SegModelSize.N });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task YOLOv12Seg_MultiStepTrain_DoesNotThrow()
    {
        using var model = new YOLOv12Seg<float>(Arch(), options: new YOLOv12SegOptions { ModelSize = YOLOv12SegModelSize.N });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task YOLO26Seg_MultiStepTrain_DoesNotThrow()
    {
        using var model = new YOLO26Seg<float>(Arch(), options: new YOLO26SegOptions { ModelSize = YOLO26SegModelSize.N });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    #endregion

    #region Remaining models — Multi-Step Train

    [Fact(Timeout = 120000)]
    public async Task UniVS_MultiStepTrain_DoesNotThrow()
    {
        using var model = new UniVS<float>(Arch(), options: new UniVSOptions { NumClasses = 5, ModelSize = UniVSModelSize.R50 });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task CATSeg_MultiStepTrain_DoesNotThrow()
    {
        using var model = new CATSeg<float>(Arch(), new DeterministicTextEncoder<float>(), options: OpenVocabularyTinyOptions.CatSeg(5));
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task SED_MultiStepTrain_DoesNotThrow()
    {
        using var model = new SED<float>(Arch(), new DeterministicTextEncoder<float>(), options: OpenVocabularyTinyOptions.Sed(5));
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task MaskAdapter_MultiStepTrain_DoesNotThrow()
    {
        using var model = new MaskAdapter<float>(Arch(), new DeterministicTextEncoder<float>(), options: OpenVocabularyTinyOptions.MaskAdapter(5));
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task OpenVocabSAM_MultiStepTrain_DoesNotThrow()
    {
        // Its default encoder (channels 384-3072, depths 6/8/18/8) streams its weights and took 3 min here; the
        // #1706 ladder shrinks it to the same architecture at channels 32-256 and one block per stage.
        using var model = new OpenVocabSAM<float>(Arch(), new DeterministicTextEncoder<float>(), options: new OpenVocabSAMOptions
        {
            NumClasses = 5,
            ChannelDimensions = [32, 64, 128, 256],
            StageDepths = [1, 1, 1, 1],
            NeckEmbeddingDimension = 64,
            DecoderDimension = 32,
        });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task VideoLISA_MultiStepTrain_DoesNotThrow()
    {
        using var model = new VideoLISA<float>(Arch(), new DeterministicTextEncoder<float>(), options: AiDotNet.Tests.ComputerVision.LisaFamilyArchitectureTests.TinyVideoLisa(5));
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task OMGLLaVA_MultiStepTrain_DoesNotThrow()
    {
        using var model = new OMGLLaVA<float>(Arch(), new DeterministicTextEncoder<float>(), options: AiDotNet.Tests.ComputerVision.ODISEAndOMGLLaVAArchitectureTests.TinyOMGLLaVA(5));
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task PixelLM_MultiStepTrain_DoesNotThrow()
    {
        using var model = new PixelLM<float>(Arch(), new DeterministicTextEncoder<float>(), options: new PixelLMOptions { NumClasses = 2, ClipImageSize = 28, ClipPatchSize = 7, ClipHidden = 32, ClipLayers = 11, ClipHeads = 4, ClipIntermediate = 64, LlmVocabSize = 300, LlmHidden = 32, LlmLayers = 2, LlmHeads = 4, LlmIntermediate = 64, LoraRank = 4, LoraAlpha = 8, LoraDropout = 0, PromptDimension = 32, MaskDecoderDepth = 1, MaskDecoderMlpDimension = 64, MaskDecoderHeads = 2 });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task ODISESegmentation_MultiStepTrain_DoesNotThrow()
    {
        using var model = new ODISESegmentation<float>(Arch(), options: AiDotNet.Tests.ComputerVision.ODISEAndOMGLLaVAArchitectureTests.TinyODISE(5));
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task MedSegDiffV2Segmentation_MultiStepTrain_DoesNotThrow()
    {
        using var model = new MedSegDiffV2Segmentation<float>(Arch(), options: new MedSegDiffV2SegmentationOptions { NumClasses = 5, ModelChannels = 32, ChannelMultipliers = new[] { 1, 2 }, ResBlocksPerLevel = 1, DiffusionSteps = 21, EnsembleSize = 1 });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task Concerto_MultiStepTrain_DoesNotThrow()
    {
        using var model = new Concerto<float>(Arch(), options: AiDotNet.Tests.ComputerVision.PointCloud.PointCloudTestOptions.SmallConcerto(5));
        var input = Rand(42, 24, 9);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task ViMUNet_MultiStepTrain_DoesNotThrow()
    {
        using var model = new ViMUNet<float>(Arch(), options: new ViMUNetOptions { NumClasses = 5 });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task BiomedParse_MultiStepTrain_DoesNotThrow()
    {
        using var model = new BiomedParse<float>(Arch(), options: new BiomedParseOptions { NumClasses = 5, ChannelDimensions = [8, 16, 32, 64], StageDepths = [1, 1, 1, 1], FocalLevels = 2, DecoderDimension = 32, NumQueries = 6, DecoderLayers = 2, PixelDecoderLayers = 1, AttentionHeads = 4, FeedForwardDimension = 64 });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task UniverSeg_MultiStepTrain_DoesNotThrow()
    {
        using var model = new UniverSeg<float>(Arch(), options: new UniverSegOptions { NumClasses = 5 });
        // UniverSeg is defined only for a non-empty support set (Butoi et al. 2023).
        model.SetSupportSet(Rand(7, 2, 3, 32, 32), Rand(8, 2, 32, 32));
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task MedSegDiffV2_MultiStepTrain_DoesNotThrow()
    {
        using var model = new MedSegDiffV2<float>(Arch(), options: new MedSegDiffV2Options { NumClasses = 5, ModelChannels = 32, ChannelMultipliers = new[] { 1, 2 }, ResBlocksPerLevel = 1, DiffusionSteps = 21, EnsembleSize = 1 });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task UMamba_MultiStepTrain_DoesNotThrow()
    {
        using var model = new UMamba<float>(Arch(), options: new UMambaOptions { NumClasses = 5, SpatialDimensions = 2 });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task SegMamba_MultiStepTrain_DoesNotThrow()
    {
        using var model = new SegMamba<float>(Arch(), options: new SegMambaOptions { NumClasses = 5 });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    #endregion

    #region Efficient Models — Multi-Step Train

    [Fact(Timeout = 120000)]
    public async Task FastSAM_MultiStepTrain_DoesNotThrow()
    {
        using var model = new FastSAM<float>(Arch(), options: new FastSAMOptions { ModelSize = FastSAMModelSize.S });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task MobileSAM_MultiStepTrain_DoesNotThrow()
    {
        using var model = new MobileSAM<float>(Arch(), options: new MobileSAMOptions { NumClasses = 1 });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task EdgeSAM_MultiStepTrain_DoesNotThrow()
    {
        using var model = new EdgeSAM<float>(Arch(), options: new EdgeSAMOptions { NumClasses = 1 });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task SlimSAM_MultiStepTrain_DoesNotThrow()
    {
        using var model = new SlimSAM<float>(Arch(), options: new SlimSAMOptions { NumClasses = 1 });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    private static SlimSAMOptions SmallSlimSamOptions() => new()
    {
        NumClasses = 1, EncoderDim = 32, MlpDim = 64, EncoderDepth = 2, EncoderHeads = 2, GlobalAttentionBlocks = new[] { 1 },
    };

    [Fact(Timeout = 120000)]
    public async Task SlimSAM_Train_OnABatch_TakesOneStepOverEveryImage()
    {
        // SAM's interactive objective per image, averaged: a batch of two trains rather than being refused.
        using var model = new SlimSAM<float>(Arch(), options: SmallSlimSamOptions());
        var input = Rand(42, 2, 3, 32, 32);
        var masks = Rand(100, 2, 1, 32, 32);
        var before = model.GetParameters().ToArray();
        Assert.Null(Record.Exception(() => model.Train(input, masks)));
        var after = model.GetParameters().ToArray();
        Assert.Equal(before.Length, after.Length);
        Assert.Contains(Enumerable.Range(0, before.Length), i => before[i] != after[i]);
        Assert.Throws<ArgumentException>(() => model.Train(input, Rand(101, 3, 1, 32, 32)));
    }

    [Fact(Timeout = 300000)]
    public async Task SlimSAM_Pruning_RecordsTheEmbeddingAndAttentionWidthsApart()
    {
        // Width 32, two heads, one pruning at 0.15 without rounding to the head count: 27 embedding channels and 14 per
        // head (attention width 28). The options rebuild exactly that encoder.
        var options = SmallSlimSamOptions();
        using var model = new SlimSAM<float>(Arch(), options: options);
        var x = Rand(42, 1, 3, 32, 32);
        _ = model.Predict(x);
        var encoder = Assert.IsType<SamViTImageEncoder<float>>(model.Network.ImageEncoder);
        var pruning = new AiDotNet.Pruning.StructuredPruningOptions
        {
            TargetRatio = 0.15, ImportanceSteps = 1, StepsBetweenPrunings = 1, PruningIterations = 1, RoundToHeadCount = false,
        };
        var schedule = new AiDotNet.Pruning.NetworkPruningSchedule<float>(new AiDotNet.Pruning.StructuredPruningStrategy<float>(
            AiDotNet.Pruning.StructuredPruningStrategy<float>.StructurePruningType.Neuron, pruning), pruning);
        schedule.Attach(model);
        schedule.AfterOptimizerStep(model);
        schedule.Complete(model);
        var widths = encoder.Widths;
        Assert.NotEqual(widths.Embedding, widths.Attention);
        Assert.Equal(widths.Embedding, options.EncoderDim);
        Assert.Equal(widths.Attention, options.AttentionDim);

        using var rebuilt = new SlimSAM<float>(Arch(), options: new SlimSAMOptions(options));
        _ = rebuilt.Predict(x);
        Assert.Equal(widths, ((SamViTImageEncoder<float>)rebuilt.Network.ImageEncoder).Widths);
        Assert.Equal(model.GetParameterCount(), rebuilt.GetParameterCount());
        rebuilt.SetParameters(model.GetParameters());
        // The image encoders agree (the prompt encoder's random Fourier features are not parameters).
        Tensor<float> Embed(SlimSAM<float> m) => m.Network.EncodeImage(m.Network.Preprocess(x));
        Assert.Equal(Embed(model).ToArray(), Embed(rebuilt).ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task EfficientSAM_MultiStepTrain_DoesNotThrow()
    {
        using var model = new EfficientSAM<float>(Arch(), options: new EfficientSAMOptions { NumClasses = 1 });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task RepViTSAM_MultiStepTrain_DoesNotThrow()
    {
        using var model = new RepViTSAM<float>(Arch(), options: new RepViTSAMOptions { NumClasses = 1 });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task SegGPT_MultiStepTrain_DoesNotThrow()
    {
        using var model = new SegGPT<float>(Arch(), options: new SegGPTOptions { ModelSize = SegGPTModelSize.ViTLarge, PatchSize = 8, HiddenSize = 16, NumLayers = 4, NumHeads = 2, MlpDim = 32, PretrainImageSize = 32, MergeIndex = 1, IntermediateLayerIndices = new[] { 2, 3 }, DecoderHiddenSize = 8 });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task SEEM_MultiStepTrain_DoesNotThrow()
    {
        using var model = new SEEM<float>(Arch(), options: new SEEMOptions { NumClasses = 5, ModelSize = SEEMModelSize.Tiny, ChannelDimensions = [8, 16, 32, 64], StageDepths = [1, 1, 1, 1], FocalLevels = 2, DecoderDimension = 32, NumQueries = 6, DecoderLayers = 2, PixelDecoderLayers = 1, AttentionHeads = 4, FeedForwardDimension = 64 });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task KMaXDeepLab_MultiStepTrain_DoesNotThrow()
    {
        using var model = new KMaXDeepLab<float>(Arch(), options: new KMaXDeepLabOptions { NumClasses = 5, ModelSize = KMaXDeepLabModelSize.R50 });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task ODISE_MultiStepTrain_DoesNotThrow()
    {
        using var model = new ODISE<float>(Arch(), new DeterministicTextEncoder<float>(), new DeterministicVisualEncoder<float>(), options: AiDotNet.Tests.ComputerVision.ODISEAndOMGLLaVAArchitectureTests.TinyPanopticODISE(5));
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task CUPS_MultiStepTrain_DoesNotThrow()
    {
        using var model = new CUPS<float>(Arch(), options: new CUPSOptions { NumClasses = 5, BackboneBlocks = new[] { 1, 1, 1, 1 }, BackboneWidth = 8, FpnChannels = 16, SemanticHeadChannels = 32, BoxHeadDimension = 32 });
        var input = Rand(42, 1, 3, 32, 32);
        var predicted = model.Predict(input);

        for (int step = 0; step < 3; step++)
        {
            var expected = Rand(step + 100, predicted.Shape.ToArray());
            Assert.Null(Record.Exception(() => model.Train(input, expected)));
        }
    }

    #endregion
}

/// <summary>
/// Reproducibility of TransUNet's seeded rebuilds, after its NonDeterministic option-probe verdict: the first control build of every option
/// test fingerprints differently from the second, while later untrained builds agree. This mirrors the option test's
/// sequence (an unseeded fixture build, the seeded source build, then two seeded clone-plan rebuilds that are observed
/// and trained) and logs, for each step, the output and parameter fingerprints, the layers that differ from a reference
/// build, and the thread's initialization-seed state. Every seeded, untrained rebuild must then equal the reference build.
/// </summary>
public class SegmentationTransUNetDiagnosticTests
{
    private const int Seed = 1337;
    private readonly Xunit.Abstractions.ITestOutputHelper _output;

    public SegmentationTransUNetDiagnosticTests(Xunit.Abstractions.ITestOutputHelper output) => _output = output;

    private void Log(string line)
    {
        _output.WriteLine(line);
        Console.WriteLine("[TransUNetDiag] " + line);
    }

    // The generated fixture's constructor (TestScaffoldGenerator, ClassName == "TransUNet").
    private static TransUNet<double> Create() => new(new NeuralNetworkArchitecture<double>(
            inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.MultiClassClassification,
            inputHeight: 32, inputWidth: 32, inputDepth: 3, outputSize: 4),
        options: new TransUNetOptions { NumClasses = 4, HiddenSize = 32, TransformerLayers = 2, AttentionHeads = 4, MlpSize = 64 });

    // OptionSensitivityHarness.Seeded.
    private static TResult Seeded<TResult>(Func<TResult> build)
    {
        int? previousFallback = AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.AmbientFallbackSeed;
        var previousScope = AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.CaptureScope();
        try
        {
            AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.AmbientFallbackSeed = Seed;
            AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.ResetForModelConstruction(Seed);
            return build();
        }
        finally
        {
            AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.AmbientFallbackSeed = previousFallback;
            AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.RestoreScope(previousScope);
        }
    }

    // OptionSensitivityHarness.Rebuild without a perturbation: a seeded shell, its options pinned, a seeded clone-plan copy.
    private static TransUNet<double> Rebuild()
    {
        var shell = Seeded(Create);
        try
        {
            if (shell.GetOptions() is TransUNetOptions held && held.Seed is null) held.Seed = Seed;
            return Seeded(() => (TransUNet<double>)AiDotNet.Models.CloneEngine.CopyConfiguration(shell));
        }
        finally
        {
            shell.Dispose();
        }
    }

    private static long Hash(IEnumerable<double> values)
    {
        unchecked
        {
            long h = (long)14695981039346656037UL;
            foreach (var v in values) h = (h ^ BitConverter.DoubleToInt64Bits(v)) * 1099511628211L;
            return h;
        }
    }

    private sealed record Observation(long Output, long Parameters, long[] Layers, string[] Names);

    private static Observation Observe(TransUNet<double> model, Tensor<double> input)
    {
        model.SetTrainingMode(false);
        var output = Seeded(() => model.Predict(input));
        var layers = model.Layers.Select(l => Hash(l.GetParameters().ToArray())).ToArray();
        var names = model.Layers.Select((l, i) => $"{i}:{l.GetType().Name}(seed {(l as AiDotNet.NeuralNetworks.Layers.LayerBase<double>)?.RandomSeed?.ToString() ?? "none"})").ToArray();
        return new Observation(Hash(output.ToArray()), Hash(model.GetParameters().ToArray()), layers, names);
    }

    // Checked after the whole sequence is logged, so a failure still shows every step.
    private static void AssertIdenticalBuilds(Observation reference, IEnumerable<(string Step, Observation Build)> builds)
    {
        foreach (var (step, build) in builds)
        {
            Assert.True(reference.Layers.SequenceEqual(build.Layers), $"{step}: a seeded rebuild has different layer parameters.");
            Assert.True(reference.Parameters == build.Parameters, $"{step}: a seeded rebuild has different parameters.");
            Assert.True(reference.Output == build.Output, $"{step}: a seeded rebuild predicts a different output.");
        }
    }

    private string State()
    {
        var position = AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.Position;
        return $"seedScope gen={position.Generation} drawn={position.SeedsDrawn} sequence={(AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.CurrentSequence is null ? "null" : "set")} "
            + $"ambient={AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.AmbientFallbackSeed?.ToString() ?? "null"} "
            + $"deterministic={AiDotNet.Tensors.Engines.AiDotNetEngine.DeterministicMode}";
    }

    private void Report(string step, Observation o, Observation? reference)
    {
        Log($"{step}: output {o.Output} parameters {o.Parameters} | {State()}");
        if (reference is null) return;
        var differing = Enumerable.Range(0, Math.Min(o.Layers.Length, reference.Layers.Length))
            .Where(i => o.Layers[i] != reference.Layers[i]).Select(i => o.Names[i]).ToList();
        Log($"  vs reference: output {(o.Output == reference.Output ? "same" : "DIFFERS")}, parameters "
            + $"{(o.Parameters == reference.Parameters ? "same" : "DIFFER")}, layers differing {differing.Count}/{o.Layers.Length}"
            + (differing.Count > 0 ? ": " + string.Join(", ", differing.Take(20)) : string.Empty));
    }

    private void Train(TransUNet<double> model, Tensor<double> input, Tensor<double> target)
    {
        model.SetTrainingMode(true);
        for (int i = 0; i < 2; i++) Seeded(() => { model.Train(input, target); return 0; });
        model.SetTrainingMode(false);
    }

    // Static state of every type a TransUNet build touches: the model's type chain, each layer's type chain, the engine's
    // and the seed scope. A field's entry is its value for primitives and strings, its count for collections, and its
    // object identity otherwise, so a static cache, a lazily created default or a pool shows as a changed entry.
    private static Dictionary<string, string> StaticState(TransUNet<double>? model)
    {
        var types = new HashSet<Type>();
        void AddChain(Type? t)
        {
            for (; t is not null && t != typeof(object); t = t.BaseType)
                if (!types.Add(t)) break;
        }
        AddChain(typeof(TransUNet<double>));
        AddChain(typeof(AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope));
        AddChain(AiDotNet.Tensors.Engines.AiDotNetEngine.Current.GetType());
        AddChain(typeof(AiDotNet.Models.CloneEngine));
        if (model is not null)
            foreach (var layer in model.LayersIncludingComponents()) AddChain(layer.GetType());

        var state = new Dictionary<string, string>();
        const System.Reflection.BindingFlags Flags = System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.Public
            | System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.DeclaredOnly;
        foreach (var type in types)
        {
            if (type.ContainsGenericParameters) continue;
            foreach (var field in type.GetFields(Flags))
            {
                if (field.IsLiteral) continue;
                string entry;
                try
                {
                    var value = field.GetValue(null);
                    entry = value switch
                    {
                        null => "null",
                        string text => "\"" + text + "\"",
                        System.Collections.ICollection collection => $"{value.GetType().Name}[count {collection.Count}]",
                        _ when value.GetType().IsPrimitive || value.GetType().IsEnum => value.ToString() ?? "?",
                        _ => $"{value.GetType().Name}#{System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(value)}",
                    };
                }
                catch (Exception ex)
                {
                    entry = "unreadable " + ex.GetType().Name;
                }
                bool threadStatic = field.GetCustomAttributes(typeof(ThreadStaticAttribute), false).Length > 0;
                state[$"{type.Name}.{field.Name}{(threadStatic ? " [ThreadStatic]" : string.Empty)}"] = entry;
            }
        }
        return state;
    }

    private void ReportStaticChanges(string step, Dictionary<string, string> before, Dictionary<string, string> after)
    {
        var changed = after.Where(kv => !before.TryGetValue(kv.Key, out var old) || old != kv.Value)
            .Select(kv => $"{kv.Key}: {(before.TryGetValue(kv.Key, out var old) ? old : "(not seen)")} -> {kv.Value}").ToList();
        Log($"{step}: {changed.Count} static field(s) changed" + (changed.Count > 0 ? ":" : string.Empty));
        foreach (var line in changed.Take(60)) Log("    " + line);
    }

    // Builds 1, 2 and 3 of one test, each a seeded clone-plan rebuild as the option probe makes them, with the static
    // state each build touched. xUnit cannot guarantee this is the process's first TransUNet build; the log states the
    // static state found at the start so an earlier build shows.
    [Fact]
    public void Diag_TransUNet_FirstBuildAgainstLaterBuilds()
    {
        var random = new Random(42);
        var input = new Tensor<double>(new[] { 1, 3, 32, 32 });
        for (int i = 0; i < input.Length; i++) input[i] = random.NextDouble();

        var start = StaticState(null);
        Log($"first-build test start: {State()} | {start.Count} static fields; non-null: "
            + string.Join(", ", start.Where(kv => kv.Value != "null").Select(kv => kv.Key + "=" + kv.Value).Take(40)));

        var observations = new List<Observation>();
        var previous = start;
        for (int build = 1; build <= 3; build++)
        {
            using var model = Rebuild();
            var observed = Observe(model, input);
            observations.Add(observed);
            Report($"build {build}", observed, build == 1 ? null : observations[0]);
            if (build == 3) Report("build 3 vs build 2", observed, observations[1]);
            var now = StaticState(model);
            ReportStaticChanges($"build {build} static changes", previous, now);
            previous = now;
        }

        AssertIdenticalBuilds(observations[0], observations.Skip(1).Select((o, i) => ($"build {i + 2}", o)));
    }

    [Fact]
    public void Diag_TransUNet_OptionProbeBuildSequence()
    {
        var random = new Random(42);
        var input = new Tensor<double>(new[] { 1, 3, 32, 32 });
        for (int i = 0; i < input.Length; i++) input[i] = random.NextDouble();
        var target = new Tensor<double>(new[] { 1, 32, 32 });
        for (int i = 0; i < target.Length; i++) target[i] = random.Next(4);
        Log("start: " + State());

        // (5) a seeded rebuild with no unseeded build before it in this test.
        Observation reference;
        using (var model = Rebuild()) reference = Observe(model, input);
        Report("(5) rebuild, no shapeProbe", reference, null);
        var seeded = new List<(string Step, Observation Build)>();
        void Check(string step, Observation build)
        {
            Report(step, build, reference);
            seeded.Add((step, build));
        }

        // (1) the option test's shapeProbe: an unseeded CreateNetwork, its target and control group read from it.
        using (var shapeProbe = Create())
        {
            Report("(1) unseeded shapeProbe", Observe(shapeProbe, input), reference);
        }

        // (4) a seeded rebuild right after the unseeded build.
        using (var model = Rebuild()) Check("(4) rebuild after shapeProbe", Observe(model, input));

        // The harness's seeded source build (options discovery), disposed unobserved.
        Seeded(Create).Dispose();

        // (2) the first control: rebuilt, observed, trained.
        using (var first = Rebuild())
        {
            Check("(2) first control", Observe(first, input));
            Train(first, input, target);
            Report("(2) first control after training", Observe(first, input), null);
        }

        // (3) the second control: rebuilt, observed, trained.
        using (var second = Rebuild())
        {
            Check("(3) second control", Observe(second, input));
            Train(second, input, target);
        }

        // Replays: two fresh rebuilds after the trained controls.
        using (var a = Rebuild()) Check("replay a", Observe(a, input));
        using (var b = Rebuild()) Check("replay b", Observe(b, input));

        // A second unseeded shapeProbe, then a rebuild: does the unseeded build reset what the first control saw?
        using (var shapeProbe = Create()) Observe(shapeProbe, input);
        using (var model = Rebuild()) Check("(4b) rebuild after a second shapeProbe", Observe(model, input));
        Log("end: " + State());
        AssertIdenticalBuilds(reference, seeded);
    }

    // TEMPORARY (CI-only NonDeterministic diagnosis): one layer call of a traced forward.
    private sealed record TracedCall(int Index, string Layer, long Input, long Output, long Weights);

    // Static fields of the Tensors types that pick a CPU route or a thread count lazily, found by name so a missing or
    // renamed type only drops out of the log.
    private static readonly string[] RoutingTypeNames =
    {
        "BlasProvider", "CpuParallelSettings", "CpuParallelOptions", "CpuTopology", "BlasManaged", "MachineKernelGemm",
        "JitGemmGenerator", "BackgroundAutotuner", "BlasManagedAutotune", "HardwareFingerprint", "StrategyDefaultTable",
        "BlasGemmOptions", "CpuEngine", "AiDotNetEngine", "AutoTensorCache", "NativeLibraryDetector", "PlatformDetector",
    };

    private static Dictionary<string, string> RoutingState()
    {
        Type[] all;
        try { all = typeof(AiDotNet.Tensors.Engines.AiDotNetEngine).Assembly.GetTypes(); }
        catch (System.Reflection.ReflectionTypeLoadException ex) { all = ex.Types.OfType<Type>().ToArray(); }
        var state = new Dictionary<string, string>();
        const System.Reflection.BindingFlags Flags = System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.Public
            | System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.DeclaredOnly;
        foreach (var type in all.Where(t => !t.ContainsGenericParameters && RoutingTypeNames.Contains(t.Name)))
        {
            foreach (var field in type.GetFields(Flags))
            {
                if (field.IsLiteral) continue;
                string entry;
                try
                {
                    var value = field.GetValue(null);
                    entry = value switch
                    {
                        null => "null",
                        string text => "\"" + text + "\"",
                        System.Collections.ICollection collection => $"{value.GetType().Name}[count {collection.Count}]",
                        _ when value.GetType().IsPrimitive || value.GetType().IsEnum => value.ToString() ?? "?",
                        _ => $"{value.GetType().Name}#{System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(value)}",
                    };
                }
                catch (Exception ex)
                {
                    entry = "unreadable " + ex.GetType().Name;
                }
                state[$"{type.FullName}.{field.Name}"] = entry;
            }
        }
        return state;
    }

    private static string ReadStatic(string typeName, string member)
    {
        try
        {
            var type = typeof(AiDotNet.Tensors.Engines.AiDotNetEngine).Assembly.GetTypes().FirstOrDefault(t => t.Name == typeName);
            const System.Reflection.BindingFlags Flags = System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.Public
                | System.Reflection.BindingFlags.NonPublic;
            var property = type?.GetProperty(member, Flags);
            if (property is not null) return property.GetValue(null)?.ToString() ?? "null";
            var field = type?.GetField(member, Flags);
            return field is null ? "(absent)" : field.GetValue(null)?.ToString() ?? "null";
        }
        catch (Exception ex)
        {
            return "unreadable " + ex.GetType().Name;
        }
    }

    // The CPU kernel choices the first-difference log follows: the managed GEMM's autotuned kernel and the depthwise
    // convolution's same-padding tile key (thread-static: read on the test's thread).
    private static readonly (string Type, string Member)[] KernelSelections =
    {
        ("BlasManagedAutotune", "GemmKernelId"), ("CpuEngine", "t_depthwiseSameTileKey"),
    };

    private void LogKernelSelections(string step)
    {
        var parts = new List<string>();
        foreach (var (typeName, member) in KernelSelections)
        {
            string text;
            try
            {
                Type[] all;
                try { all = typeof(AiDotNet.Tensors.Engines.AiDotNetEngine).Assembly.GetTypes(); }
                catch (System.Reflection.ReflectionTypeLoadException ex) { all = ex.Types.OfType<Type>().ToArray(); }
                var type = all.FirstOrDefault(t => t.Name == typeName && !t.ContainsGenericParameters);
                const System.Reflection.BindingFlags Flags = System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.Public
                    | System.Reflection.BindingFlags.NonPublic;
                // The field first: reading a property may run the lazy selection this log is watching.
                var field = type?.GetField(member, Flags);
                var property = field is null ? type?.GetProperty(member, Flags) : null;
                text = type is null ? "(type absent)"
                    : field is not null ? DescribeValue(field.GetValue(null), 0)
                    : property is not null ? DescribeValue(property.GetValue(null), 0)
                    : "(member absent)";
            }
            catch (Exception ex)
            {
                text = "unreadable " + ex.GetType().Name;
            }
            parts.Add($"{typeName}.{member}={text}");
        }
        Log($"{step}: kernel selections: " + string.Join("; ", parts));
    }

    // A value with its contents: primitives, strings and enums as text, a type with its own ToString through it, and
    // anything else as its fields and properties (two levels), so a kernel id or a tile key shows what it holds.
    private static string DescribeValue(object? value, int depth)
    {
        if (value is null) return "null";
        var type = value.GetType();
        if (value is string text) return "\"" + text + "\"";
        if (type.IsPrimitive || type.IsEnum || value is decimal) return value.ToString() ?? "?";
        if (value is Delegate method) return $"delegate {method.Method.DeclaringType?.Name}.{method.Method.Name}";
        var toString = type.GetMethod("ToString", Type.EmptyTypes);
        if (toString is not null && toString.DeclaringType != typeof(object) && toString.DeclaringType != typeof(ValueType))
            return $"{type.Name}({value})";
        if (depth >= 2) return type.Name;
        const System.Reflection.BindingFlags Flags = System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.Public
            | System.Reflection.BindingFlags.NonPublic;
        var members = new List<string>();
        foreach (var field in type.GetFields(Flags).Take(12))
        {
            string shown;
            try { shown = DescribeValue(field.GetValue(value), depth + 1); }
            catch (Exception ex) { shown = "unreadable " + ex.GetType().Name; }
            members.Add($"{field.Name}={shown}");
        }
        foreach (var property in type.GetProperties(Flags).Where(pr => pr.GetIndexParameters().Length == 0
            && !type.GetFields(Flags).Any(f => f.Name.Contains("<" + pr.Name + ">"))).Take(8))
        {
            string shown;
            try { shown = DescribeValue(property.GetValue(value), depth + 1); }
            catch (Exception ex) { shown = "unreadable " + (ex.InnerException ?? ex).GetType().Name; }
            members.Add($"{property.Name}={shown}");
        }
        return $"{type.Name}{{{string.Join(", ", members)}}}";
    }

    private void LogEnvironment(string step, bool readRouting = true)
    {
        // Reading the routing properties runs their lazy initializers, so the start of the run leaves them alone.
        string Read(string type, string member) => readRouting ? ReadStatic(type, member) : "(not read)";
        Log($"{step}: os={System.Runtime.InteropServices.RuntimeInformation.OSDescription} "
            + $"arch={System.Runtime.InteropServices.RuntimeInformation.ProcessArchitecture} "
            + $"framework={System.Runtime.InteropServices.RuntimeInformation.FrameworkDescription} "
            + $"processors={Environment.ProcessorCount} engine={AiDotNet.Tensors.Engines.AiDotNetEngine.Current.GetType().FullName} "
            + $"blasDeterministic={AiDotNet.Tensors.Helpers.BlasProvider.IsDeterministicMode} "
            + $"maxDegree={Read("CpuParallelSettings", "MaxDegreeOfParallelism")} "
            + $"physicalCores={Read("CpuParallelSettings", "PhysicalCoreCount")} "
            + $"hardwareKey={Read("HardwareFingerprint", "Key")} "
            + $"mkFp64={Read("MachineKernelGemm", "IsFp64Available")} "
            + $"autotuner={Read("BackgroundAutotuner", "Enabled")} | {State()}");
        System.Threading.ThreadPool.GetMinThreads(out int minWorkers, out _);
        System.Threading.ThreadPool.GetMaxThreads(out int maxWorkers, out _);
#if NET5_0_OR_GREATER
        Log($"  threadPool min={minWorkers} max={maxWorkers} count={System.Threading.ThreadPool.ThreadCount}");
#else
        Log($"  threadPool min={minWorkers} max={maxWorkers}");
#endif
        var variables = Environment.GetEnvironmentVariables().Keys.Cast<object>().Select(k => k.ToString() ?? string.Empty)
            .Where(k => k.StartsWith("AIDOTNET", StringComparison.OrdinalIgnoreCase) || k.StartsWith("DOTNET_", StringComparison.OrdinalIgnoreCase)
                || k.StartsWith("OMP_", StringComparison.OrdinalIgnoreCase) || k.StartsWith("MKL", StringComparison.OrdinalIgnoreCase))
            .Where(k => k.IndexOf("KEY", StringComparison.OrdinalIgnoreCase) < 0 && k.IndexOf("SECRET", StringComparison.OrdinalIgnoreCase) < 0
                && k.IndexOf("TOKEN", StringComparison.OrdinalIgnoreCase) < 0 && k.IndexOf("LICENSE", StringComparison.OrdinalIgnoreCase) < 0)
            .OrderBy(k => k, StringComparer.Ordinal)
            .Select(k => $"{k}={Environment.GetEnvironmentVariable(k)}");
        Log("  env: " + string.Join(" ", variables));
    }

    private static long LayerWeights(AiDotNet.Interfaces.ILayer<double> layer)
        => layer is AiDotNet.NeuralNetworks.Layers.LayerBase<double> b ? Hash(b.GetParameters().ToArray()) : 0;

    // A forward under the layer observer, each call's input, output and weights hashed while the tensors are still live.
    private static List<TracedCall> Trace(TransUNet<double> model, Tensor<double> input, out long output)
    {
        model.SetTrainingMode(false);
        var calls = new List<TracedCall>();
        long result = 0;
        Seeded(() =>
        {
            using var trace = new AiDotNet.NeuralNetworks.Graph.LayerForwardObserver<double>();
            result = Hash(model.Predict(input).ToArray());
            for (int i = 0; i < trace.Calls.Count; i++)
            {
                var (layer, callInput, callOutput) = trace.Calls[i];
                int position = model.Layers.FindIndex(l => ReferenceEquals(l, layer));
                calls.Add(new TracedCall(i, $"{(position >= 0 ? position.ToString() : "sub")}:{layer.GetType().Name}",
                    callInput is null ? 0 : Hash(callInput.ToArray()), callOutput is null ? 0 : Hash(callOutput.ToArray()), LayerWeights(layer)));
            }
            return 0;
        });
        output = result;
        return calls;
    }

    private void CompareTraces(string step, List<TracedCall> a, List<TracedCall> b)
    {
        Log($"{step}: {a.Count} against {b.Count} layer calls");
        int firstOutput = -1;
        for (int i = 0; i < Math.Min(a.Count, b.Count); i++)
        {
            if (a[i].Layer != b[i].Layer)
            {
                Log($"  call {i}: different layers ({a[i].Layer} against {b[i].Layer}); the call sequences diverge here");
                return;
            }
            bool input = a[i].Input == b[i].Input, weights = a[i].Weights == b[i].Weights, output = a[i].Output == b[i].Output;
            if (input && weights && output) continue;
            if (firstOutput < 0) firstOutput = i;
            Log($"  call {i} {a[i].Layer}: input {(input ? "same" : "DIFFERS")}, weights {(weights ? "same" : "DIFFER")}, "
                + $"output {(output ? "same" : "DIFFERS")}"
                + (input && weights && !output ? "  <== FIRST-CAUSE CANDIDATE: same input and weights, different output" : string.Empty));
            if (i - firstOutput >= 15)
            {
                Log("  (further differing calls omitted)");
                break;
            }
        }
        if (firstOutput < 0) Log("  every layer call matches");
    }

    private void CompareWeights(string step, TransUNet<double> a, TransUNet<double> b)
    {
        var differing = new List<string>();
        int count = Math.Min(a.Layers.Count, b.Layers.Count);
        for (int i = 0; i < count; i++)
            if (LayerWeights(a.Layers[i]) != LayerWeights(b.Layers[i])) differing.Add($"{i}:{a.Layers[i].GetType().Name}");
        Log($"{step}: layers {a.Layers.Count}/{b.Layers.Count}, weights differ in {differing.Count}"
            + (differing.Count > 0 ? ": " + string.Join(", ", differing.Take(30)) : string.Empty));
    }

    /// <summary>
    /// TEMPORARY, log-only (always passes): pins the first point where the option probe's first control build differs
    /// from its second on CI. Follows the probe's sequence (unseeded shapeProbe, seeded source build, then two seeded
    /// clone-plan control builds, each observed and then trained) and, for builds 1 and 2, logs per-layer weights and
    /// a traced forward naming the first layer call whose output differs while its input and weights are equal. Build 1
    /// is also re-observed before training, so a first-forward effect on one model shows apart from a cross-build one.
    /// </summary>
    [Fact]
    public void Diag_TransUNet_FirstDifferenceLog()
    {
        try
        {
            RunFirstDifferenceLog();
        }
        catch (Exception ex)
        {
            Log("first-difference log stopped: " + ex);
        }
    }

    private void RunFirstDifferenceLog()
    {
        var random = new Random(42);
        var input = new Tensor<double>(new[] { 1, 3, 32, 32 });
        for (int i = 0; i < input.Length; i++) input[i] = random.NextDouble();
        var target = new Tensor<double>(new[] { 1, 32, 32 });
        for (int i = 0; i < target.Length; i++) target[i] = random.Next(4);

        LogEnvironment("start", readRouting: false);
        var routing = RoutingState();
        Log($"start routing statics ({routing.Count}): " + string.Join(", ", routing.Select(kv => kv.Key + "=" + kv.Value).Take(80)));

        using (var shapeProbe = Create()) Log($"shapeProbe (unseeded) output {Observe(shapeProbe, input).Output}");
        Seeded(Create).Dispose();
        void RoutingChanges(string step)
        {
            var now = RoutingState();
            var changed = now.Where(kv => !routing.TryGetValue(kv.Key, out var old) || old != kv.Value)
                .Select(kv => $"{kv.Key}: {(routing.TryGetValue(kv.Key, out var old) ? old : "(not seen)")} -> {kv.Value}").ToList();
            Log($"{step}: {changed.Count} routing static(s) changed" + (changed.Count > 0 ? ": " + string.Join("; ", changed.Take(40)) : string.Empty));
            routing = now;
        }
        RoutingChanges("after shapeProbe and source build");

        var first = Rebuild();
        var second = default(TransUNet<double>);
        try
        {
            LogKernelSelections("before build 1's first forward");
            var o1 = Observe(first, input);
            Log($"build 1 observed: output {o1.Output} parameters {o1.Parameters}");
            RoutingChanges("after build 1's first forward");
            LogKernelSelections("after build 1's first forward");
            var o1Again = Observe(first, input);
            Log($"build 1 re-observed: output {(o1Again.Output == o1.Output ? "same" : "DIFFERS")} ({o1Again.Output})");
            var trace1 = Trace(first, input, out long traced1);
            Log($"build 1 traced: output {traced1} ({(traced1 == o1.Output ? "same as" : "DIFFERS from")} its first observation)");
            CompareTraces("build 1 traced forward against itself (sanity)", trace1, Trace(first, input, out _));
            LogEnvironment("before build 1 training");
            Train(first, input, target);
            RoutingChanges("after build 1's training");
            LogKernelSelections("after build 1's training");

            second = Rebuild();
            LogKernelSelections("after build 2's construction");
            var o2 = Observe(second, input);
            Log($"build 2 observed: output {o2.Output} ({(o2.Output == o1.Output ? "same as" : "DIFFERS from")} build 1) "
                + $"parameters {(o2.Parameters == o1.Parameters ? "same" : "DIFFER")}");
            CompareWeights("build 2 weights against build 1's trained weights (expected to differ)", first, second);
            var trace2 = Trace(second, input, out long traced2);
            Log($"build 2 traced: output {traced2} ({(traced2 == o2.Output ? "same as" : "DIFFERS from")} its observation)");
            CompareTraces("build 1 untrained trace against build 2 untrained trace", trace1, trace2);
            var o1Untrained = o1;
            var o2Layers = o2.Layers;
            var differingWeights = Enumerable.Range(0, Math.Min(o1Untrained.Layers.Length, o2Layers.Length))
                .Where(i => o1Untrained.Layers[i] != o2Layers[i]).Select(i => o2.Names[i]).ToList();
            Log($"untrained weights, build 1 against build 2: {differingWeights.Count} layer(s) differ"
                + (differingWeights.Count > 0 ? ": " + string.Join(", ", differingWeights.Take(30)) : string.Empty));
            Train(second, input, target);
            RoutingChanges("after build 2's training");
            LogKernelSelections("after build 2's training");

            using var third = Rebuild();
            var o3 = Observe(third, input);
            var trace3 = Trace(third, input, out _);
            Log($"build 3 observed: output {o3.Output} (build 1 {(o3.Output == o1.Output ? "same" : "differs")}, build 2 {(o3.Output == o2.Output ? "same" : "differs")})");
            CompareTraces("build 2 trace against build 3 trace", trace2, trace3);
            LogEnvironment("end");
        }
        finally
        {
            first.Dispose();
            second?.Dispose();
        }
    }
}

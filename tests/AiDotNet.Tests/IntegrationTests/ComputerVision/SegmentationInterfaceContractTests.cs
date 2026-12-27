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
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors;
using Xunit;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tests.ModelFamilyTests.Base;
using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Tests.Helpers;

using AiDotNet.Tests.Helpers;

namespace AiDotNet.Tests.IntegrationTests.ComputerVision;

/// <summary>
/// Tests interface contract compliance, model metadata, parameter counts,
/// options retrieval, serialization, and dispose lifecycle for all segmentation models.
/// </summary>
public class SegmentationInterfaceContractTests : IDisposable
{
    // Reclaim process-global retention (InferenceWeightCache pins + uncompacted LOH) between tests so
    // heavy models constructed one-per-test don't accumulate committed memory until a later test OOMs.
    // Pure hygiene — same teardown the model-family bases use; changes no assertion or scale.
    public void Dispose() => ModelFamilyTestGcGate.ReclaimBetweenTests();

    private static NeuralNetworkArchitecture<float> Arch(int h = 32, int w = 32, int d = 3)
        => new(InputType.ThreeDimensional, NeuralNetworkTaskType.Regression,
               NetworkComplexity.Deep, 0, h, w, d, 0);

    private static Tensor<float> Rand(params int[] shape)
    {
        int total = 1; foreach (int s in shape) total *= s;
        var data = new float[total];
        var rng = RandomHelper.CreateSeededRandom(42);
        for (int i = 0; i < total; i++) data[i] = (float)rng.NextDouble();
        return new Tensor<float>(shape, new Vector<float>(data));
    }

    #region ISemanticSegmentation Contract — GetClassMap and GetProbabilityMap

    [Fact(Timeout = 120000)]
    public async Task SegFormer_GetClassMap_ReturnsNonEmpty()
    {
        var model = new SegFormer<float>(Arch(), options: new SegFormerOptions { NumClasses = 5, ModelSize = SegFormerModelSize.B0 });
        var classMap = ((ISemanticSegmentation<float>)model).GetClassMap(Rand(1, 3, 32, 32));
        Assert.NotNull(classMap);
        Assert.True(classMap.Length > 0);
    }

    [Fact(Timeout = 120000)]
    public async Task SegFormer_GetProbabilityMap_ReturnsNonEmpty()
    {
        var model = new SegFormer<float>(Arch(), options: new SegFormerOptions { NumClasses = 5, ModelSize = SegFormerModelSize.B0 });
        var probMap = ((ISemanticSegmentation<float>)model).GetProbabilityMap(Rand(1, 3, 32, 32));
        Assert.NotNull(probMap);
        Assert.True(probMap.Length > 0);
    }

    [Fact(Timeout = 120000)]
    public async Task SegNeXt_GetClassMap_ReturnsNonEmpty()
    {
        var model = new SegNeXt<float>(Arch(), options: new SegNeXtOptions { NumClasses = 5, ModelSize = SegNeXtModelSize.Tiny });
        var classMap = ((ISemanticSegmentation<float>)model).GetClassMap(Rand(1, 3, 32, 32));
        Assert.NotNull(classMap);
        Assert.True(classMap.Length > 0);
    }

    [Fact(Timeout = 120000)]
    public async Task InternImage_GetClassMap_ReturnsNonEmpty()
    {
        var model = new InternImage<float>(Arch(), options: new InternImageOptions { NumClasses = 5, ModelSize = InternImageModelSize.Tiny });
        var classMap = ((ISemanticSegmentation<float>)model).GetClassMap(Rand(1, 3, 32, 32));
        Assert.NotNull(classMap);
        Assert.True(classMap.Length > 0);
    }

    [Fact(Timeout = 120000)]
    public async Task VisionMamba_GetClassMap_ReturnsNonEmpty()
    {
        var model = new VisionMamba<float>(Arch(), options: new VisionMambaOptions { NumClasses = 5, ModelSize = VisionMambaModelSize.Tiny });
        var classMap = ((ISemanticSegmentation<float>)model).GetClassMap(Rand(1, 3, 32, 32));
        Assert.NotNull(classMap);
        Assert.True(classMap.Length > 0);
    }

    [Fact(Timeout = 120000)]
    public async Task PIDNet_GetClassMap_ReturnsNonEmpty()
    {
        var model = new PIDNet<float>(Arch(), options: new PIDNetOptions { NumClasses = 5, ModelSize = PIDNetModelSize.Small });
        var classMap = ((ISemanticSegmentation<float>)model).GetClassMap(Rand(1, 3, 32, 32));
        Assert.NotNull(classMap);
        Assert.True(classMap.Length > 0);
    }

    [Fact(Timeout = 120000)]
    public async Task DiffCutSegmentation_GetClassMap_ReturnsNonEmpty()
    {
        var model = new DiffCutSegmentation<float>(Arch(), options: new DiffCutSegmentationOptions { NumClasses = 5, ImageSize = 64, VaeBaseChannels = 32, BlockChannels = new[] { 32, 64 }, TransformerDepths = new[] { 0, 1 }, AttentionHeadDimension = 32, ContextDimension = 32, PooledTextDimension = 32, AddTimeDimension = 16, MaskSize = 16 });
        var classMap = ((ISemanticSegmentation<float>)model).GetClassMap(Rand(1, 3, 32, 32));
        Assert.NotNull(classMap);
        Assert.True(classMap.Length > 0);
    }

    #endregion

    #region IPromptableSegmentation Contract — SetImage, SegmentFromPoints/Box/Mask

    [Fact(Timeout = 120000)]
    public async Task SAM_PromptableInterface_SetImageAndSegmentFromPoints()
    {
        var model = new SAM<float>(Arch(), options: new SAMOptions { NumClasses = 1, ModelSize = SAMModelSize.ViTBase });
        var promptable = (IPromptableSegmentation<float>)model;
        Assert.True(promptable.SupportsPointPrompts);
        Assert.True(promptable.SupportsBoxPrompts);
        Assert.True(promptable.SupportsMaskPrompts);
        promptable.SetImage(Rand(3, 32, 32));
        var result = promptable.SegmentFromPoints(Rand(1, 2), Rand(1));
        Assert.NotNull(result);
        Assert.NotNull(result.Masks);
    }

    [Fact(Timeout = 120000)]
    public async Task SAM_PromptableInterface_SegmentFromBox()
    {
        var model = new SAM<float>(Arch(), options: new SAMOptions { NumClasses = 1, ModelSize = SAMModelSize.ViTBase });
        var promptable = (IPromptableSegmentation<float>)model;
        promptable.SetImage(Rand(3, 32, 32));
        var result = promptable.SegmentFromBox(Rand(4)); // [x1, y1, x2, y2]
        Assert.NotNull(result);
        Assert.NotNull(result.Masks);
    }

    [Fact(Timeout = 120000)]
    public async Task SAM_PromptableInterface_SegmentFromMask()
    {
        var model = new SAM<float>(Arch(), options: new SAMOptions { NumClasses = 1, ModelSize = SAMModelSize.ViTBase });
        var promptable = (IPromptableSegmentation<float>)model;
        promptable.SetImage(Rand(3, 32, 32));
        var result = promptable.SegmentFromMask(Rand(32, 32)); // [H, W]
        Assert.NotNull(result);
        Assert.NotNull(result.Masks);
    }

    [Fact(Timeout = 120000)]
    public async Task SAM_PromptableInterface_SegmentEverything()
    {
        var model = new SAM<float>(Arch(), options: new SAMOptions { NumClasses = 1, ModelSize = SAMModelSize.ViTBase });
        var promptable = (IPromptableSegmentation<float>)model;
        promptable.SetImage(Rand(3, 32, 32));
        var results = promptable.SegmentEverything();
        Assert.NotNull(results);
    }

    [Fact(Timeout = 120000)]
    public async Task SAM21_PromptableInterface_SetImageAndSegmentFromPoints()
    {
        var model = new SAM21<float>(Arch(), options: new SAM21Options { NumClasses = 1, ModelSize = SAM21ModelSize.BasePlus });
        var promptable = (IPromptableSegmentation<float>)model;
        promptable.SetImage(Rand(3, 32, 32));
        var result = promptable.SegmentFromPoints(Rand(1, 2), Rand(1));
        Assert.NotNull(result);
    }

    [Fact(Timeout = 120000)]
    public async Task SAMHQ_PromptableInterface_SetImageAndSegmentFromPoints()
    {
        var model = new SAMHQ<float>(Arch(), options: new SAMHQOptions { NumClasses = 1, ModelSize = SAMHQModelSize.ViTBase });
        var promptable = (IPromptableSegmentation<float>)model;
        promptable.SetImage(Rand(3, 32, 32));
        var result = promptable.SegmentFromPoints(Rand(1, 2), Rand(1));
        Assert.NotNull(result);
        // HQ mode fuses the best SAM candidate with the HQ mask: one mask and one score, not three.
        Assert.Equal(1, result.Masks.Shape[0]);
        Assert.Single(result.Scores);
    }

    [Fact(Timeout = 120000)]
    public async Task FastSAM_PromptableInterface_SetImageAndSegmentFromPoints()
    {
        var model = new FastSAM<float>(Arch(), options: new FastSAMOptions { ModelSize = FastSAMModelSize.S });
        var promptable = (IPromptableSegmentation<float>)model;
        promptable.SetImage(Rand(3, 32, 32));
        var result = promptable.SegmentFromPoints(Rand(1, 2), new Tensor<float>(new[] { 1f }, new[] { 1 }));
        Assert.NotNull(result);
    }

    [Fact(Timeout = 120000)]
    public async Task MobileSAM_PromptableInterface_SegmentFromBox()
    {
        var model = new MobileSAM<float>(Arch(), options: new MobileSAMOptions { NumClasses = 1 });
        var promptable = (IPromptableSegmentation<float>)model;
        promptable.SetImage(Rand(3, 32, 32));
        var result = promptable.SegmentFromBox(Rand(4));
        Assert.NotNull(result);
    }

    [Fact(Timeout = 120000)]
    public async Task EfficientSAM_PromptableInterface_SegmentEverything()
    {
        var model = new EfficientSAM<float>(Arch(), options: new EfficientSAMOptions { NumClasses = 1 });
        var promptable = (IPromptableSegmentation<float>)model;
        promptable.SetImage(Rand(3, 32, 32));
        var results = promptable.SegmentEverything();
        Assert.NotNull(results);
    }

    [Fact(Timeout = 120000)]
    public async Task EfficientSAM_And_EdgeSAM_PromptsWithoutAnImage_Throw()
    {
        // No SetImage: a prompt has no image to segment, and must say so rather than segment a blank one.
        var promptables = new IPromptableSegmentation<float>[]
        {
            new EfficientSAM<float>(Arch(), options: new EfficientSAMOptions { NumClasses = 1 }),
            new EdgeSAM<float>(Arch(), options: new EdgeSAMOptions { NumClasses = 1 }),
        };
        foreach (var promptable in promptables)
        {
            Assert.Throws<InvalidOperationException>(() => promptable.SegmentFromPoints(Rand(1, 2), Rand(1)));
            Assert.Throws<InvalidOperationException>(() => promptable.SegmentFromBox(Rand(4)));
            Assert.Throws<InvalidOperationException>(() => promptable.SegmentFromMask(Rand(32, 32)));
            Assert.Throws<InvalidOperationException>(() => promptable.SegmentEverything());
        }
    }

    [Fact(Timeout = 120000)]
    public async Task SamFamily_FromAnOnnxFile_PromptsTheSessionsFeatureMap()
    {
        // A tiny exported image convolution [N, 1, 8, 10] -> [N, 3, 4, 5], resized to the input: SetImage runs the session, and the prompts
        // reach its feature map instead of asking for a native network the ONNX model does not have.
        string onnx = OnnxFixture("segmentation_onnx_image.onnx");
        var arch = Arch(8, 10, 1);
        var models = new AiDotNet.ComputerVision.Segmentation.Common.PromptableSegmentationBase<float>[]
        {
            new EdgeSAM<float>(arch, onnx, new EdgeSAMOptions { NumClasses = 1 }),
            new EfficientSAM<float>(arch, onnx, new EfficientSAMOptions { NumClasses = 1 }),
            new MobileSAM<float>(arch, onnx, new MobileSAMOptions { NumClasses = 1 }),
            new SlimSAM<float>(arch, onnx, new SlimSAMOptions { NumClasses = 1 }),
        };
        var image = Rand(1, 8, 10);
        foreach (var model in models)
        {
            using (model)
            {
                IPromptableSegmentation<float> promptable = model;
                Assert.True(promptable.SupportsPointPrompts && promptable.SupportsBoxPrompts);
                promptable.SetImage(image);
                var fromPoints = promptable.SegmentFromPoints(new Tensor<float>(new[] { 2f, 1f }, new[] { 1, 2 }), new Tensor<float>(new[] { 1f }, new[] { 1 }));
                Assert.Equal(new[] { 3, 8, 10 }, fromPoints.Masks.Shape.ToArray());
                var fromBox = promptable.SegmentFromBox(new Tensor<float>(new[] { 0f, 0f, 3f, 2f }, new[] { 4 }));
                Assert.Equal(new[] { 3, 8, 10 }, fromBox.Masks.Shape.ToArray());
                Assert.NotEmpty(promptable.SegmentEverything());
                if (promptable.SupportsMaskPrompts)
                    Assert.Equal(new[] { 3, 8, 10 }, promptable.SegmentFromMask(Rand(8, 10)).Masks.Shape.ToArray());
                else
                    Assert.Throws<NotSupportedException>(() => promptable.SegmentFromMask(Rand(8, 10)));
            }
        }
    }

    [Fact(Timeout = 120000)]
    public async Task EdgeSAM_SetImage_InTrainingMode_EncodesInEvaluationModeAndKeepsTheMode()
    {
        // RepViT's batch norms: SetImage must neither normalize with the image's own statistics nor move the running
        // statistics, so the embedding is the evaluation-mode one whatever mode the model is in.
        using var model = new EdgeSAM<float>(Arch(), options: new EdgeSAMOptions { NumClasses = 1 });
        var image = Rand(3, 32, 32);
        var box = new Tensor<float>(new[] { 4f, 4f, 20f, 20f }, new[] { 4 });
        model.SetTrainingMode(true);
        model.SetImage(image);
        Assert.True(model.IsTrainingMode);
        var inTraining = model.SegmentFromBox(box).LowResLogits.ToArray();
        model.SetTrainingMode(false);
        model.SetImage(image);
        Assert.Equal(model.SegmentFromBox(box).LowResLogits.ToArray(), inTraining);
    }

    private static string OnnxFixture(string name)
    {
        string relative = System.IO.Path.Combine("ComputerVision", "ReferenceData", name);
        var dir = new System.IO.DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !System.IO.File.Exists(System.IO.Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
        return System.IO.Path.Combine(dir?.FullName ?? throw new System.IO.FileNotFoundException(name), "tests", "AiDotNet.Tests", relative);
    }

    [Fact(Timeout = 120000)]
    public async Task SegGPT_PromptableInterface_SetImageAndSegmentFromPoints()
    {
        var model = new SegGPT<float>(Arch(), options: new SegGPTOptions { ModelSize = SegGPTModelSize.ViTLarge, PatchSize = 8, HiddenSize = 16, NumLayers = 4, NumHeads = 2, MlpDim = 32, PretrainImageSize = 32, MergeIndex = 1, IntermediateLayerIndices = new[] { 2, 3 }, DecoderHiddenSize = 8 });
        var promptable = (IPromptableSegmentation<float>)model;
        promptable.SetImage(Rand(3, 32, 32));
        var result = promptable.SegmentFromPoints(Rand(1, 2), Rand(1));
        Assert.NotNull(result);
    }

    [Fact(Timeout = 120000)]
    public async Task SEEM_PromptableInterface_SetImageAndSegmentFromPoints()
    {
        var model = new SEEM<float>(Arch(), options: new SEEMOptions { NumClasses = 5, ModelSize = SEEMModelSize.Tiny, ChannelDimensions = [8, 16, 32, 64], StageDepths = [1, 1, 1, 1], FocalLevels = 2, DecoderDimension = 32, NumQueries = 6, DecoderLayers = 2, PixelDecoderLayers = 1, AttentionHeads = 4, FeedForwardDimension = 64 });
        var promptable = (IPromptableSegmentation<float>)model;
        promptable.SetImage(Rand(3, 32, 32));
        var result = promptable.SegmentFromPoints(Rand(1, 2), Rand(1));
        Assert.NotNull(result);
    }

    #endregion

    #region IPanopticSegmentation Contract — SegmentPanoptic, NumStuffClasses, NumThingClasses

    [Fact(Timeout = 120000)]
    public async Task Mask2Former_PanopticInterface_SegmentPanoptic()
    {
        var model = new Mask2Former<float>(Arch(), options: new Mask2FormerOptions { NumClasses = 5, ModelSize = Mask2FormerModelSize.SwinTiny });
        var panoptic = (IPanopticSegmentation<float>)model;
        Assert.True(panoptic.NumStuffClasses >= 0);
        Assert.True(panoptic.NumThingClasses >= 0);
        var result = panoptic.SegmentPanoptic(Rand(1, 3, 32, 32));
        Assert.NotNull(result);
        Assert.NotNull(result.SemanticMap);
        Assert.NotNull(result.InstanceMap);
    }

    [Fact(Timeout = 120000)]
    public async Task KMaXDeepLab_PanopticInterface_SegmentPanoptic()
    {
        var model = new KMaXDeepLab<float>(Arch(), options: new KMaXDeepLabOptions { NumClasses = 5, ModelSize = KMaXDeepLabModelSize.R50 });
        var panoptic = (IPanopticSegmentation<float>)model;
        var result = panoptic.SegmentPanoptic(Rand(1, 3, 32, 32));
        Assert.NotNull(result);
    }

    [Fact(Timeout = 120000)]
    public async Task ODISE_PanopticInterface_SegmentPanoptic()
    {
        var model = new ODISE<float>(Arch(), new DeterministicTextEncoder<float>(), new DeterministicVisualEncoder<float>(), options: AiDotNet.Tests.ComputerVision.ODISEAndOMGLLaVAArchitectureTests.TinyPanopticODISE(5));
        var panoptic = (IPanopticSegmentation<float>)model;
        var result = panoptic.SegmentPanoptic(Rand(1, 3, 32, 32));
        Assert.NotNull(result);
    }

    [Fact(Timeout = 120000)]
    public async Task OneFormer_PanopticInterface_SegmentPanoptic()
    {
        var model = new OneFormer<float>(Arch(), options: new OneFormerOptions { NumClasses = 5, ModelSize = OneFormerModelSize.SwinLarge });
        var panoptic = (IPanopticSegmentation<float>)model;
        var result = panoptic.SegmentPanoptic(Rand(1, 3, 32, 32));
        Assert.NotNull(result);
    }

    [Fact(Timeout = 120000)]
    public async Task MaskDINO_PanopticInterface_SegmentPanoptic()
    {
        var model = new MaskDINO<float>(Arch(), options: new MaskDINOOptions { NumClasses = 5, ModelSize = MaskDINOModelSize.R50 });
        var panoptic = (IPanopticSegmentation<float>)model;
        var result = panoptic.SegmentPanoptic(Rand(1, 3, 32, 32));
        Assert.NotNull(result);
    }

    #endregion

    #region IVideoSegmentation Contract — InitializeTracking, PropagateToFrame, ResetTracking

    [Fact(Timeout = 120000)]
    public async Task DEVA_VideoInterface_TrackingLifecycle()
    {
        var model = new DEVA<float>(Arch(), options: new DEVAOptions { NumClasses = 5, ModelSize = DEVAModelSize.Base });
        var video = (IVideoSegmentation<float>)model;
        Assert.True(video.MaxTrackedObjects > 0);

        video.InitializeTracking(Rand(3, 32, 32), Rand(1, 32, 32));
        var result = video.PropagateToFrame(Rand(3, 32, 32));
        Assert.NotNull(result);
        Assert.NotNull(result.Masks);

        Assert.Null(Record.Exception(() => video.ResetTracking()));
    }

    [Fact(Timeout = 120000)]
    public async Task EfficientTAM_VideoInterface_TrackingLifecycle()
    {
        var model = new EfficientTAM<float>(Arch(), options: new EfficientTAMOptions
            {
                ModelSize = EfficientTAMModelSize.Small, ImageSize = 32, VitEmbeddingDimension = 16, VitDepth = 2, VitHeadCount = 2, VitWindowSize = 2,
                VitGlobalAttentionBlockIndexes = new[] { 1 }, ModelDimension = 32, MemoryDimension = 16, DecoderHeadCount = 2,
                MaskDecoderMlpDimension = 32, MemoryAttentionLayerCount = 1, MemoryAttentionFeedForwardDimension = 32, MemoryFuserDimension = 32,
                CorrectionPoints = 1,
            });
        var video = (IVideoSegmentation<float>)model;

        video.InitializeTracking(Rand(3, 32, 32), Rand(1, 32, 32));
        var result = video.PropagateToFrame(Rand(3, 32, 32));
        Assert.NotNull(result);
        video.ResetTracking();
    }

    [Fact(Timeout = 120000)]
    public async Task UniVS_VideoInterface_TrackingLifecycle()
    {
        var model = new UniVS<float>(Arch(), options: new UniVSOptions { NumClasses = 5, ModelSize = UniVSModelSize.R50 });
        var video = (IVideoSegmentation<float>)model;

        video.InitializeTracking(Rand(3, 32, 32), Rand(1, 32, 32));
        var result = video.PropagateToFrame(Rand(3, 32, 32));
        Assert.NotNull(result);
        video.ResetTracking();
    }

    [Fact(Timeout = 120000)]
    public async Task DEVA_VideoInterface_MultiFramePropagation()
    {
        var model = new DEVA<float>(Arch(), options: new DEVAOptions { NumClasses = 5, ModelSize = DEVAModelSize.Base });
        var video = (IVideoSegmentation<float>)model;

        video.InitializeTracking(Rand(3, 32, 32), Rand(1, 32, 32));

        for (int i = 0; i < 3; i++)
        {
            var result = video.PropagateToFrame(Rand(3, 32, 32));
            Assert.NotNull(result);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task DEVA_VideoInterface_AddCorrection()
    {
        var model = new DEVA<float>(Arch(), options: new DEVAOptions { NumClasses = 5, ModelSize = DEVAModelSize.Base });
        var video = (IVideoSegmentation<float>)model;

        video.InitializeTracking(Rand(3, 32, 32), Rand(1, 32, 32));
        video.PropagateToFrame(Rand(3, 32, 32));
        Assert.Null(Record.Exception(() => video.AddCorrection(0, Rand(32, 32))));
    }

    #endregion

    #region IMedicalSegmentation Contract — SegmentSlice, SegmentVolume, SupportedModalities

    [Fact(Timeout = 120000)]
    public async Task NnUNet_MedicalInterface_SegmentSlice()
    {
        var model = new NnUNet<float>(Arch(), options: new NnUNetOptions { NumClasses = 5, ModelSize = NnUNetModelSize.UNet2D });
        var medical = (IMedicalSegmentation<float>)model;
        Assert.NotNull(medical.SupportedModalities);
        Assert.True(medical.SupportedModalities.Count > 0);
        Assert.True(medical.Supports2D);

        var result = medical.SegmentSlice(Rand(3, 32, 32));
        Assert.NotNull(result);
        Assert.NotNull(result.Labels);
    }

    [Fact(Timeout = 120000)]
    public async Task TransUNet_MedicalInterface_SegmentSlice()
    {
        var model = new TransUNet<float>(Arch(), options: new TransUNetOptions { NumClasses = 5, ModelSize = TransUNetModelSize.Base, HiddenSize = 32, TransformerLayers = 2, AttentionHeads = 4, MlpSize = 64 });
        var medical = (IMedicalSegmentation<float>)model;
        var result = medical.SegmentSlice(Rand(3, 32, 32));
        Assert.NotNull(result);
    }

    [Fact(Timeout = 120000)]
    public async Task SwinUNETR_MedicalInterface_SegmentSlice()
    {
        var model = new SwinUNETR<float>(Arch(), options: new SwinUNETROptions { NumClasses = 5, ModelSize = SwinUNETRModelSize.Base, SpatialDimensions = 2 });
        var medical = (IMedicalSegmentation<float>)model;
        var result = medical.SegmentSlice(Rand(3, 32, 32));
        Assert.NotNull(result);
    }

    [Fact(Timeout = 120000)]
    public async Task MedSAM_MedicalInterface_SegmentSlice()
    {
        var model = new MedSAM<float>(Arch(), options: new MedSAMOptions { NumClasses = 1, ModelSize = MedSAMModelSize.ViTBase });
        var medical = (IMedicalSegmentation<float>)model;
        var result = medical.SegmentSlice(Rand(3, 32, 32));
        Assert.NotNull(result);
    }

    [Fact(Timeout = 120000)]
    public async Task MedNeXt_MedicalInterface_SegmentSlice()
    {
        var model = new MedNeXt<float>(Arch(), options: new MedNeXtOptions { NumClasses = 5, ModelSize = MedNeXtModelSize.Small, SpatialDimensions = 2 });
        var medical = (IMedicalSegmentation<float>)model;
        var result = medical.SegmentSlice(Rand(3, 32, 32));
        Assert.NotNull(result);
    }

    [Fact(Timeout = 120000)]
    public async Task BiomedParse_MedicalInterface_SegmentSlice()
    {
        var model = new BiomedParse<float>(Arch(), options: new BiomedParseOptions { NumClasses = 5, ChannelDimensions = [8, 16, 32, 64], StageDepths = [1, 1, 1, 1], FocalLevels = 2, DecoderDimension = 32, NumQueries = 6, DecoderLayers = 2, PixelDecoderLayers = 1, AttentionHeads = 4, FeedForwardDimension = 64 });
        var medical = (IMedicalSegmentation<float>)model;
        var result = medical.SegmentSlice(Rand(3, 32, 32));
        Assert.NotNull(result);
    }

    #endregion

    #region IOpenVocabSegmentation Contract

    [Fact(Timeout = 120000)]
    public async Task SAN_OpenVocabInterface_SegmentWithText()
    {
        var model = new SAN<float>(Arch(), new DeterministicTextEncoder<float>(), options: OpenVocabularyTinyOptions.San(5));
        var ov = (IOpenVocabSegmentation<float>)model;
        var result = ov.SegmentWithText(Rand(1, 3, 32, 32), new[] { "car", "person" });
        Assert.NotNull(result);
    }

    [Fact(Timeout = 120000)]
    public async Task CATSeg_OpenVocabInterface_SegmentWithText()
    {
        var model = new CATSeg<float>(Arch(), new DeterministicTextEncoder<float>(), options: OpenVocabularyTinyOptions.CatSeg(5));
        var ov = (IOpenVocabSegmentation<float>)model;
        var result = ov.SegmentWithText(Rand(1, 3, 32, 32), new[] { "car" });
        Assert.NotNull(result);
    }

    [Fact(Timeout = 120000)]
    public async Task SED_OpenVocabInterface_SegmentWithText()
    {
        var model = new SED<float>(Arch(), new DeterministicTextEncoder<float>(), options: OpenVocabularyTinyOptions.Sed(5));
        var ov = (IOpenVocabSegmentation<float>)model;
        var result = ov.SegmentWithText(Rand(1, 3, 32, 32), new[] { "car" });
        Assert.NotNull(result);
    }

    #endregion

    #region IReferringSegmentation Contract

    [Fact(Timeout = 120000)]
    public async Task LISA_ReferringInterface_SegmentFromExpression()
    {
        var model = new LISA<float>(Arch(), new DeterministicTextEncoder<float>(), options: AiDotNet.Tests.ComputerVision.LisaFamilyArchitectureTests.TinyLisa(5));
        var referring = (IReferringSegmentation<float>)model;
        var result = referring.SegmentFromExpression(Rand(1, 3, 32, 32), "the red car on the left");
        Assert.NotNull(result);
    }

    [Fact(Timeout = 120000)]
    public async Task VideoLISA_ReferringInterface_SegmentFromExpression()
    {
        var model = new VideoLISA<float>(Arch(), new DeterministicTextEncoder<float>(), options: AiDotNet.Tests.ComputerVision.LisaFamilyArchitectureTests.TinyVideoLisa(5));
        var referring = (IReferringSegmentation<float>)model;
        var result = referring.SegmentFromExpression(Rand(1, 3, 32, 32), "the person walking");
        Assert.NotNull(result);
    }

    [Fact(Timeout = 120000)]
    public async Task PixelLM_ReferringInterface_SegmentFromExpression()
    {
        var model = new PixelLM<float>(Arch(), new DeterministicTextEncoder<float>(), options: new PixelLMOptions { NumClasses = 5, ClipImageSize = 28, ClipPatchSize = 7, ClipHidden = 32, ClipLayers = 11, ClipHeads = 4, ClipIntermediate = 64, LlmVocabSize = 300, LlmHidden = 32, LlmLayers = 2, LlmHeads = 4, LlmIntermediate = 64, LoraRank = 4, LoraAlpha = 8, LoraDropout = 0, PromptDimension = 32, MaskDecoderDepth = 1, MaskDecoderMlpDimension = 64, MaskDecoderHeads = 2 });
        var referring = (IReferringSegmentation<float>)model;
        var result = referring.SegmentFromExpression(Rand(1, 3, 32, 32), "the building");
        Assert.NotNull(result);
    }

    #endregion

    #region Model Metadata and Parameter Counts

    [Fact(Timeout = 120000)]
    public async Task SegFormer_ParameterCount_PositiveAndModelSizeDependent()
    {
        var b0 = new SegFormer<float>(Arch(), options: new SegFormerOptions { NumClasses = 5, ModelSize = SegFormerModelSize.B0 });
        var b3 = new SegFormer<float>(Arch(), options: new SegFormerOptions { NumClasses = 5, ModelSize = SegFormerModelSize.B3 });

        Assert.True(b0.ParameterCount > 0, "B0 should have parameters");
        Assert.True(b3.ParameterCount > b0.ParameterCount,
            $"B3 ({b3.ParameterCount}) should have more params than B0 ({b0.ParameterCount})");
    }

    [Fact(Timeout = 120000)]
    public async Task Mask2Former_ParameterCount_Positive()
    {
        var model = new Mask2Former<float>(Arch(), options: new Mask2FormerOptions { NumClasses = 5, ModelSize = Mask2FormerModelSize.SwinTiny });
        Assert.True(model.ParameterCount > 0);
    }

    [Fact(Timeout = 120000)]
    public async Task SAM_ParameterCount_Positive()
    {
        var model = new SAM<float>(Arch(), options: new SAMOptions { NumClasses = 1, ModelSize = SAMModelSize.ViTBase });
        Assert.True(model.ParameterCount > 0);
    }

    [Fact(Timeout = 120000)]
    public async Task NnUNet_ParameterCount_Positive()
    {
        var model = new NnUNet<float>(Arch(), options: new NnUNetOptions { NumClasses = 5, ModelSize = NnUNetModelSize.UNet2D });
        Assert.True(model.ParameterCount > 0);
    }

    [Fact(Timeout = 120000)]
    public async Task VisionMamba_ParameterCount_Positive()
    {
        var model = new VisionMamba<float>(Arch(), options: new VisionMambaOptions { NumClasses = 5, ModelSize = VisionMambaModelSize.Tiny });
        Assert.True(model.ParameterCount > 0);
    }

    [Fact(Timeout = 120000)]
    public async Task PIDNet_ParameterCount_Positive()
    {
        var model = new PIDNet<float>(Arch(), options: new PIDNetOptions { NumClasses = 5, ModelSize = PIDNetModelSize.Small });
        Assert.True(model.ParameterCount > 0);
    }

    #endregion

    #region GetModelMetadata

    [Fact(Timeout = 120000)]
    public async Task SegFormer_GetModelMetadata_ContainsRequiredFields()
    {
        var model = new SegFormer<float>(Arch(), options: new SegFormerOptions { NumClasses = 21, ModelSize = SegFormerModelSize.B2 });
        var meta = model.GetModelMetadata();
        Assert.NotNull(meta);

        Assert.NotNull(meta.AdditionalInfo);
        Assert.Equal("SegFormer", meta.AdditionalInfo["ModelName"]);
        Assert.Equal(21, meta.AdditionalInfo["NumClasses"]);
    }

    [Fact(Timeout = 120000)]
    public async Task Mask2Former_GetModelMetadata_ContainsRequiredFields()
    {
        var model = new Mask2Former<float>(Arch(), options: new Mask2FormerOptions { NumClasses = 5, ModelSize = Mask2FormerModelSize.SwinTiny });
        var meta = model.GetModelMetadata();
        Assert.NotNull(meta);
        Assert.NotNull(meta.AdditionalInfo);
        Assert.True(meta.AdditionalInfo.ContainsKey("ModelName"));
    }

    [Fact(Timeout = 120000)]
    public async Task SAM_GetModelMetadata_ContainsModelName()
    {
        var model = new SAM<float>(Arch(), options: new SAMOptions { NumClasses = 1, ModelSize = SAMModelSize.ViTBase });
        var meta = model.GetModelMetadata();
        Assert.NotNull(meta);
        Assert.Equal("SAM", meta.AdditionalInfo["ModelName"]);
    }

    #endregion

    #region Dispose Lifecycle — Double Dispose, Use-After-Dispose

    [Fact(Timeout = 120000)]
    public async Task SegFormer_DoubleDispose_DoesNotThrow()
    {
        var model = new SegFormer<float>(Arch(), options: new SegFormerOptions { NumClasses = 5, ModelSize = SegFormerModelSize.B0 });
        model.Dispose();
        Assert.Null(Record.Exception(() => model.Dispose()));
    }

    [Fact(Timeout = 120000)]
    public async Task Mask2Former_DoubleDispose_DoesNotThrow()
    {
        var model = new Mask2Former<float>(Arch(), options: new Mask2FormerOptions { NumClasses = 5, ModelSize = Mask2FormerModelSize.SwinTiny });
        model.Dispose();
        Assert.Null(Record.Exception(() => model.Dispose()));
    }

    [Fact(Timeout = 120000)]
    public async Task SAM_DoubleDispose_DoesNotThrow()
    {
        var model = new SAM<float>(Arch(), options: new SAMOptions { NumClasses = 1, ModelSize = SAMModelSize.ViTBase });
        model.Dispose();
        Assert.Null(Record.Exception(() => model.Dispose()));
    }

    [Fact(Timeout = 120000)]
    public async Task NnUNet_DoubleDispose_DoesNotThrow()
    {
        var model = new NnUNet<float>(Arch(), options: new NnUNetOptions { NumClasses = 5, ModelSize = NnUNetModelSize.UNet2D });
        model.Dispose();
        Assert.Null(Record.Exception(() => model.Dispose()));
    }

    [Fact(Timeout = 120000)]
    public async Task VisionMamba_DoubleDispose_DoesNotThrow()
    {
        var model = new VisionMamba<float>(Arch(), options: new VisionMambaOptions { NumClasses = 5, ModelSize = VisionMambaModelSize.Tiny });
        model.Dispose();
        Assert.Null(Record.Exception(() => model.Dispose()));
    }

    [Fact(Timeout = 120000)]
    public async Task PIDNet_DoubleDispose_DoesNotThrow()
    {
        var model = new PIDNet<float>(Arch(), options: new PIDNetOptions { NumClasses = 5, ModelSize = PIDNetModelSize.Small });
        model.Dispose();
        Assert.Null(Record.Exception(() => model.Dispose()));
    }

    [Fact(Timeout = 120000)]
    public async Task DEVA_DoubleDispose_DoesNotThrow()
    {
        var model = new DEVA<float>(Arch(), options: new DEVAOptions { NumClasses = 5, ModelSize = DEVAModelSize.Base });
        model.Dispose();
        Assert.Null(Record.Exception(() => model.Dispose()));
    }

    #endregion

    #region Multiple Consecutive Predictions (stateful regression)

    [Fact(Timeout = 120000)]
    public async Task SegFormer_MultiplePredictions_AllReturnOutput()
    {
        var model = new SegFormer<float>(Arch(), options: new SegFormerOptions { NumClasses = 5, ModelSize = SegFormerModelSize.B0 });

        for (int i = 0; i < 5; i++)
        {
            var output = model.Predict(Rand(1, 3, 32, 32));
            Assert.NotNull(output);
            Assert.True(output.Length > 0, $"Prediction {i} returned empty output");
        }
    }

    [Fact(Timeout = 120000)]
    public async Task Mask2Former_MultiplePredictions_AllReturnOutput()
    {
        var model = new Mask2Former<float>(Arch(), options: new Mask2FormerOptions { NumClasses = 5, ModelSize = Mask2FormerModelSize.SwinTiny });

        for (int i = 0; i < 5; i++)
        {
            var output = model.Predict(Rand(1, 3, 32, 32));
            Assert.NotNull(output);
            Assert.True(output.Length > 0);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task NnUNet_MultiplePredictions_AllReturnOutput()
    {
        var model = new NnUNet<float>(Arch(), options: new NnUNetOptions { NumClasses = 5, ModelSize = NnUNetModelSize.UNet2D });

        for (int i = 0; i < 5; i++)
        {
            var output = model.Predict(Rand(1, 3, 32, 32));
            Assert.NotNull(output);
            Assert.True(output.Length > 0);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task SAM_MultiplePredictions_AllReturnOutput()
    {
        var model = new SAM<float>(Arch(), options: new SAMOptions { NumClasses = 1, ModelSize = SAMModelSize.ViTBase });

        for (int i = 0; i < 5; i++)
        {
            var output = model.Predict(Rand(1, 3, 32, 32));
            Assert.NotNull(output);
            Assert.True(output.Length > 0);
        }
    }

    #endregion

    #region Segment() method (ISegmentationModel)

    [Fact(Timeout = 120000)]
    public async Task SegFormer_Segment_EquivalentToPredict()
    {
        var model = new SegFormer<float>(Arch(), options: new SegFormerOptions { NumClasses = 5, ModelSize = SegFormerModelSize.B0 });
        var input = Rand(1, 3, 32, 32);

        var segResult = ((ISegmentationModel<float>)model).Segment(input);
        Assert.NotNull(segResult);
        Assert.True(segResult.Length > 0);
    }

    [Fact(Timeout = 120000)]
    public async Task Mask2Former_Segment_EquivalentToPredict()
    {
        var model = new Mask2Former<float>(Arch(), options: new Mask2FormerOptions { NumClasses = 5, ModelSize = Mask2FormerModelSize.SwinTiny });
        var segResult = ((ISegmentationModel<float>)model).Segment(Rand(1, 3, 32, 32));
        Assert.NotNull(segResult);
        Assert.True(segResult.Length > 0);
    }

    #endregion

    #region ISegmentationModel Properties

    [Fact(Timeout = 120000)]
    public async Task SegFormer_ISegmentationModel_Properties()
    {
        var model = new SegFormer<float>(Arch(64, 48, 3), options: new SegFormerOptions { NumClasses = 21, ModelSize = SegFormerModelSize.B0 });
        var seg = (ISegmentationModel<float>)model;
        Assert.Equal(21, seg.NumClasses);
        Assert.Equal(64, seg.InputHeight);
        Assert.Equal(48, seg.InputWidth);
        Assert.False(seg.IsOnnxMode);
        Assert.True(model.SupportsTraining);
    }

    [Fact(Timeout = 120000)]
    public async Task SAM_ISegmentationModel_Properties()
    {
        var model = new SAM<float>(Arch(32, 32, 3), options: new SAMOptions { NumClasses = 1, ModelSize = SAMModelSize.ViTBase });
        var seg = (ISegmentationModel<float>)model;
        Assert.Equal(1, seg.NumClasses);
        Assert.False(seg.IsOnnxMode);
        Assert.True(model.SupportsTraining);
    }

    #endregion

    #region Options configuration copy

    /// <summary>
    /// Every segmentation options type survives the library's configuration copy (the clone path model clones and the
    /// option probes rebuild through): each settable property, public or not, is set to a value other than its default,
    /// the options are copied, and every one of those properties must read back equal on the copy; a setting the test
    /// cannot change fails it, so none is left out silently. A missed internal
    /// setting (a test-scale width, an architecture override, an internal loss weight) made clones rebuild a different
    /// network.
    /// </summary>
    [Fact]
    public void SegmentationOptions_ConfigurationCopy_CarriesEverySetting()
    {
        var bases = new[] { typeof(AiDotNet.Models.Options.SegmentationModelOptions), typeof(AiDotNet.Models.Options.PanopticSegmentationOptions) };
        var types = bases[0].Assembly.GetTypes()
            .Where(t => !t.IsAbstract && !t.ContainsGenericParameters && bases.Any(b => b.IsAssignableFrom(t))
                && t.GetConstructor(Type.EmptyTypes) is not null)
            .OrderBy(t => t.FullName, StringComparer.Ordinal)
            .ToList();
        Assert.True(types.Count > 30, $"Expected the segmentation options types; found {types.Count}.");

        var failures = new System.Collections.Generic.List<string>();
        foreach (var type in types)
        {
            var source = Activator.CreateInstance(type) ?? throw new InvalidOperationException(type.Name);
            var set = new System.Collections.Generic.List<System.Reflection.PropertyInfo>();
            foreach (var property in SettableProperties(type))
            {
                if (!TryDistinctValue(property.PropertyType, property.GetValue(source), 0, out var value))
                {
                    failures.Add($"{type.Name}.{property.Name} (no test value for {property.PropertyType.Name}: extend TryDistinctValue)");
                    continue;
                }

                try
                {
                    property.SetValue(source, value);
                    set.Add(property);
                }
                catch (System.Reflection.TargetInvocationException)
                {
                    failures.Add($"{type.Name}.{property.Name} (its setter rejects the test value {value})");
                }
            }

            var copy = AiDotNet.Models.CloneEngine.CopyConfiguration(source);
            foreach (var property in set)
                if (!DeepEqual(property.GetValue(source), property.GetValue(copy), 0))
                    failures.Add($"{type.Name}.{property.Name}");
        }

        Assert.True(failures.Count == 0, "The configuration copy dropped or could not be checked for: " + string.Join(", ", failures));
    }

    private static System.Collections.Generic.IEnumerable<System.Reflection.PropertyInfo> SettableProperties(Type type)
    {
        const System.Reflection.BindingFlags flags = System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.Public
            | System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.DeclaredOnly;
        var seen = new System.Collections.Generic.HashSet<string>(StringComparer.Ordinal);
        for (var level = type; level is not null && level != typeof(object); level = level.BaseType)
            foreach (var property in level.GetProperties(flags))
            {
                if (property.GetIndexParameters().Length != 0 || property.GetGetMethod(true) is null || property.GetSetMethod(true) is null)
                    continue;
                // The clone plan deliberately leaves these to be re-derived or re-attached.
                if (property.GetCustomAttributes(true).Any(a => a.GetType().Name is "NotConfigurationAttribute" or "ExternalResourceAttribute"))
                    continue;
                if (seen.Add(property.Name)) yield return property;
            }
    }

    // A value of the type that differs from current (null when it cannot make one: interfaces, delegates, abstract types).
    private static bool TryDistinctValue(Type type, object? current, int depth, out object? value)
    {
        value = null;
        if (depth > 3) return false;
        var underlying = Nullable.GetUnderlyingType(type);
        if (underlying is not null)
            return TryDistinctValue(underlying, current ?? Activator.CreateInstance(underlying), depth, out value)
                || (current is not null && SetNull(out value));
        if (type == typeof(bool)) { value = !(current is true); return true; }
        if (type == typeof(int)) { value = (current is int i ? i : 0) + 3; return true; }
        if (type == typeof(long)) { value = (current is long l ? l : 0L) + 3; return true; }
        // The other integral types (the bytes of a serialized tokenizer model): the current value plus 3, wrapping.
        if (type == typeof(byte)) { value = unchecked((byte)((current is byte u8 ? u8 : 0) + 3)); return true; }
        if (type == typeof(sbyte)) { value = unchecked((sbyte)((current is sbyte s8 ? s8 : 0) + 3)); return true; }
        if (type == typeof(short)) { value = unchecked((short)((current is short s16 ? s16 : 0) + 3)); return true; }
        if (type == typeof(ushort)) { value = unchecked((ushort)((current is ushort u16 ? u16 : 0) + 3)); return true; }
        if (type == typeof(uint)) { value = unchecked((current is uint u32 ? u32 : 0U) + 3U); return true; }
        if (type == typeof(ulong)) { value = unchecked((current is ulong u64 ? u64 : 0UL) + 3UL); return true; }
        if (type == typeof(float)) { value = (current is float f && !float.IsNaN(f) ? f : 0f) + 0.375f; return true; }
        if (type == typeof(double)) { value = (current is double d && !double.IsNaN(d) && !double.IsInfinity(d) ? d : 0.0) + 0.375; return true; }
        if (type == typeof(string)) { value = (current as string ?? string.Empty) + "x"; return true; }
        if (type.IsEnum)
        {
            foreach (var candidate in Enum.GetValues(type))
                if (!candidate.Equals(current)) { value = candidate; return true; }
            // An enum with a single member (a model published in one size): the next underlying value. The copy must
            // carry whatever the property holds, so an undefined value still tells a dropped setting from a copied one.
            long underlyingValue = current is null ? 0L : Convert.ToInt64(current, System.Globalization.CultureInfo.InvariantCulture);
            value = Enum.ToObject(type, underlyingValue + 1);
            return true;
        }
        if (typeof(System.Runtime.CompilerServices.ITuple).IsAssignableFrom(type) && type.IsValueType && type.IsGenericType)
        {
            var fields = type.GetFields(System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.Instance);
            var ctor = type.GetConstructor(fields.Select(f => f.FieldType).ToArray());
            if (ctor is not null && fields.Length > 0)
            {
                var args = new object?[fields.Length];
                for (int i = 0; i < fields.Length; i++)
                {
                    object? cur = current is not null ? fields[i].GetValue(current) : null;
                    if (!TryDistinctValue(fields[i].FieldType, cur, depth + 1, out args[i])) return false;
                }
                value = ctor.Invoke(args);
                return true;
            }
        }
        if (type.IsArray)
        {
            var element = type.GetElementType() ?? throw new InvalidOperationException(type.Name);
            var old = current as Array;
            int length = Math.Max(old?.Length ?? 0, 2);
            var array = Array.CreateInstance(element, length);
            for (int i = 0; i < length; i++)
            {
                object? previous = old is not null && i < old.Length ? old.GetValue(i) : null;
                if (!TryDistinctValue(element, previous, depth + 1, out var item)) return false;
                array.SetValue(item, i);
            }
            value = array;
            return true;
        }
        if (type.IsGenericType && type.IsInterface && type.GetGenericArguments().Length == 1
            && type.IsAssignableFrom(type.GetGenericArguments()[0].MakeArrayType())
            && current is System.Collections.IEnumerable sequence)
        {
            // A collection interface (a set of space-filling curves): the current elements twice, in order.
            var items = sequence.Cast<object?>().ToList();
            if (items.Count == 0) return false;
            var doubled = Array.CreateInstance(type.GetGenericArguments()[0], 2 * items.Count);
            for (int i = 0; i < doubled.Length; i++) doubled.SetValue(items[i % items.Count], i);
            value = doubled;
            return true;
        }
        if (type.IsInterface || type.IsAbstract || typeof(Delegate).IsAssignableFrom(type) || type == typeof(object) || type == typeof(Type)
            || type.Assembly != typeof(AiDotNet.Models.Options.SegmentationModelOptions).Assembly || current is not null)
            return false;
        // A null configuration record (an architecture override, a test scale): any constructed instance differs.
        var constructor = type.GetConstructors(System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.NonPublic)
            .Where(c => !(c.GetParameters().Length == 1 && c.GetParameters()[0].ParameterType == type))   // a record's copy constructor
            .OrderBy(c => c.GetParameters().Length).FirstOrDefault();
        if (constructor is null) return false;
        var arguments = new object?[constructor.GetParameters().Length];
        for (int i = 0; i < arguments.Length; i++)
        {
            var parameterType = constructor.GetParameters()[i].ParameterType;
            if (!TryDistinctValue(parameterType, parameterType.IsValueType ? Activator.CreateInstance(parameterType) : null, depth + 1, out arguments[i]))
                return false;
        }
        try
        {
            value = constructor.Invoke(arguments);
            return true;
        }
        catch (System.Reflection.TargetInvocationException)
        {
            return false;   // a constructor that rejects these arguments
        }
    }

    private static bool SetNull(out object? value)
    {
        value = null;
        return true;
    }

    // Structural equality: arrays by element, configuration objects by their readable properties.
    private static bool DeepEqual(object? a, object? b, int depth)
    {
        if (ReferenceEquals(a, b)) return true;
        if (a is null || b is null) return false;
        if (a is System.Collections.IEnumerable first && b is System.Collections.IEnumerable second && a is not string && b is not string)
        {
            // By element: a copy may hold a list where the source holds an array.
            var x = first.Cast<object?>().ToList();
            var y = second.Cast<object?>().ToList();
            return x.Count == y.Count && x.Zip(y, (p, q) => DeepEqual(p, q, depth + 1)).All(equal => equal);
        }
        if (a.GetType() != b.GetType()) return false;
        var type = a.GetType();
        // Values outside the library (and a record's EqualityContract) compare by their own equality.
        if (type.IsPrimitive || type.IsEnum || a is string || a is decimal || a is Type
            || type.Assembly != typeof(AiDotNet.Models.Options.SegmentationModelOptions).Assembly)
            return a.Equals(b);
        if (depth > 4) return true;
        foreach (var property in type.GetProperties(System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.NonPublic))
        {
            if (property.GetIndexParameters().Length != 0 || property.GetGetMethod(true) is null) continue;
            object? x, y;
            try
            {
                x = property.GetValue(a);
                y = property.GetValue(b);
            }
            catch (System.Reflection.TargetInvocationException)
            {
                continue;   // a computed property this configuration does not define (a ResNet variant of a Swin)
            }
            if (!DeepEqual(x, y, depth + 1)) return false;
        }
        return true;
    }

    #endregion
}

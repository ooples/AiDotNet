using AiDotNet.ComputerVision.Segmentation.OpenVocabulary;
using AiDotNet.ComputerVision.Segmentation.Interactive;
using AiDotNet.ComputerVision.Segmentation.Referring;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors;
using Xunit;
using AiDotNet.Tensors.Helpers;
using System.Threading.Tasks;

using System;
using AiDotNet.Tests.Helpers;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.IntegrationTests.ComputerVision;

/// <summary>
/// Integration tests for Open-Vocabulary (OpenVocabSAM, CATSeg, MaskAdapter, SAN, SED),
/// Interactive (SegGPT, SEEM), and
/// Referring (LISA, VideoLISA, OMGLLaVA, PixelLM) segmentation models.
/// </summary>
public class OpenVocabInteractiveReferringSegmentationIntegrationTests : IDisposable
{
    public void Dispose() => ModelFamilyTestGcGate.ReclaimBetweenTests();

    private static NeuralNetworkArchitecture<double> Arch(int h = 32, int w = 32, int d = 3)
        => new(InputType.ThreeDimensional, NeuralNetworkTaskType.Regression,
               NetworkComplexity.Deep, 0, h, w, d, 0);

    private static Tensor<double> Rand(params int[] shape)
    {
        int total = 1; foreach (int s in shape) total *= s;
        var data = new double[total];
        var rng = RandomHelper.CreateSeededRandom(42);
        for (int i = 0; i < total; i++) data[i] = rng.NextDouble();
        return new Tensor<double>(shape, new Vector<double>(data));
    }

    #region OpenVocabSAM

    [Fact(Timeout = 120000)]
    public async Task OpenVocabSAM_Construction_Succeeds()
    {
        using var model = new OpenVocabSAM<double>(Arch(), new DeterministicTextEncoder<double>());
        Assert.NotNull(model);
        Assert.True(model.SupportsTraining);
    }

    [Fact(Timeout = 120000)]
    public async Task OpenVocabSAM_Predict_ReturnsOutput()
    {
        using var model = new OpenVocabSAM<double>(Arch(), new DeterministicTextEncoder<double>());
        var output = model.Predict(Rand(1, 3, 32, 32));
        Assert.NotNull(output);
        Assert.True(output.Length > 0);
    }

    [Fact(Timeout = 120000)]
    public async Task OpenVocabSAM_Dispose_DoesNotThrow()
    {
        var model = new OpenVocabSAM<double>(Arch(), new DeterministicTextEncoder<double>());
        Assert.Null(Record.Exception(() => model.Dispose()));
    }

    #endregion

    #region CATSeg

    [Fact(Timeout = 120000)]
    public async Task CATSeg_Construction_Succeeds()
    {
        using var model = new CATSeg<double>(Arch(), new DeterministicTextEncoder<double>());
        Assert.NotNull(model);
        Assert.True(model.SupportsTraining);
    }

    [Fact(Timeout = 120000)]
    public async Task CATSeg_Predict_ReturnsOutput()
    {
        using var model = new CATSeg<double>(Arch(), new DeterministicTextEncoder<double>());
        var output = model.Predict(Rand(1, 3, 32, 32));
        Assert.NotNull(output);
        Assert.True(output.Length > 0);
    }

    [Fact(Timeout = 120000)]
    public async Task CATSeg_Dispose_DoesNotThrow()
    {
        var model = new CATSeg<double>(Arch(), new DeterministicTextEncoder<double>());
        Assert.Null(Record.Exception(() => model.Dispose()));
    }

    #endregion

    #region MaskAdapter

    [Fact(Timeout = 120000)]
    public async Task MaskAdapter_Construction_Succeeds()
    {
        using var model = new MaskAdapter<double>(Arch(), new DeterministicTextEncoder<double>());
        Assert.NotNull(model);
        Assert.True(model.SupportsTraining);
    }

    [Fact(Timeout = 120000)]
    public async Task MaskAdapter_Predict_ReturnsOutput()
    {
        using var model = new MaskAdapter<double>(Arch(), new DeterministicTextEncoder<double>());
        var output = model.Predict(Rand(1, 3, 32, 32));
        Assert.NotNull(output);
        Assert.True(output.Length > 0);
    }

    [Fact(Timeout = 120000)]
    public async Task MaskAdapter_Dispose_DoesNotThrow()
    {
        var model = new MaskAdapter<double>(Arch(), new DeterministicTextEncoder<double>());
        Assert.Null(Record.Exception(() => model.Dispose()));
    }

    #endregion

    #region SAN

    [Fact(Timeout = 120000)]
    public async Task SAN_Construction_Succeeds()
    {
        using var model = new SAN<double>(Arch(), new DeterministicTextEncoder<double>());
        Assert.NotNull(model);
        Assert.True(model.SupportsTraining);
    }

    [Fact(Timeout = 120000)]
    public async Task SAN_Predict_ReturnsOutput()
    {
        using var model = new SAN<double>(Arch(), new DeterministicTextEncoder<double>());
        var output = model.Predict(Rand(1, 3, 32, 32));
        Assert.NotNull(output);
        Assert.True(output.Length > 0);
    }

    [Fact(Timeout = 120000)]
    public async Task SAN_Dispose_DoesNotThrow()
    {
        var model = new SAN<double>(Arch(), new DeterministicTextEncoder<double>());
        Assert.Null(Record.Exception(() => model.Dispose()));
    }

    #endregion

    #region SED

    [Fact(Timeout = 120000)]
    public async Task SED_Construction_Succeeds()
    {
        using var model = new SED<double>(Arch(), new DeterministicTextEncoder<double>());
        Assert.NotNull(model);
        Assert.True(model.SupportsTraining);
    }

    [Fact(Timeout = 120000)]
    public async Task SED_Predict_ReturnsOutput()
    {
        using var model = new SED<double>(Arch(), new DeterministicTextEncoder<double>());
        var output = model.Predict(Rand(1, 3, 32, 32));
        Assert.NotNull(output);
        Assert.True(output.Length > 0);
    }

    [Fact(Timeout = 120000)]
    public async Task SED_Dispose_DoesNotThrow()
    {
        var model = new SED<double>(Arch(), new DeterministicTextEncoder<double>());
        Assert.Null(Record.Exception(() => model.Dispose()));
    }

    #endregion

    #region SegGPT

    [Fact(Timeout = 120000)]
    public async Task SegGPT_Construction_Succeeds()
    {
        using var model = new SegGPT<double>(Arch(), options: new SegGPTOptions { ModelSize = SegGPTModelSize.ViTLarge });
        Assert.NotNull(model);
        Assert.True(model.SupportsTraining);
    }

    [Fact(Timeout = 120000)]
    public async Task SegGPT_Predict_ReturnsOutput()
    {
        using var model = new SegGPT<double>(Arch(), options: new SegGPTOptions { ModelSize = SegGPTModelSize.ViTLarge });
        var output = model.Predict(Rand(1, 3, 32, 32));
        Assert.NotNull(output);
        Assert.True(output.Length > 0);
    }

    [Fact(Timeout = 120000)]
    public async Task SegGPT_Dispose_DoesNotThrow()
    {
        var model = new SegGPT<double>(Arch());
        Assert.Null(Record.Exception(() => model.Dispose()));
    }

    #endregion

    #region SEEM

    [Fact(Timeout = 120000)]
    public async Task SEEM_Construction_Succeeds()
    {
        using var model = new SEEM<double>(Arch(), options: new SEEMOptions { ModelSize = SEEMModelSize.Tiny });
        Assert.NotNull(model);
        Assert.True(model.SupportsTraining);
    }

    [Fact(Timeout = 120000)]
    public async Task SEEM_Predict_ReturnsOutput()
    {
        using var model = new SEEM<double>(Arch(), options: new SEEMOptions { ModelSize = SEEMModelSize.Tiny });
        var output = model.Predict(Rand(1, 3, 32, 32));
        Assert.NotNull(model);
        Assert.True(output.Length > 0);
    }

    [Fact(Timeout = 120000)]
    public async Task SEEM_Dispose_DoesNotThrow()
    {
        var model = new SEEM<double>(Arch());
        Assert.Null(Record.Exception(() => model.Dispose()));
    }

    #endregion

    #region LISA

    [Fact(Timeout = 120000)]
    public async Task LISA_Construction_Succeeds()
    {
        using var model = new LISA<double>(Arch(), new DeterministicTextEncoder<double>());
        Assert.NotNull(model);
        Assert.True(model.SupportsTraining);
    }

    [Fact(Timeout = 120000)]
    public async Task LISA_Predict_ReturnsOutput()
    {
        using var model = new LISA<double>(Arch(), new DeterministicTextEncoder<double>());
        var output = model.Predict(Rand(1, 3, 32, 32));
        Assert.NotNull(output);
        Assert.True(output.Length > 0);
    }

    [Fact(Timeout = 120000)]
    public async Task LISA_Dispose_DoesNotThrow()
    {
        var model = new LISA<double>(Arch(), new DeterministicTextEncoder<double>());
        Assert.Null(Record.Exception(() => model.Dispose()));
    }

    #endregion

    #region VideoLISA

    [Fact(Timeout = 120000)]
    public async Task VideoLISA_Construction_Succeeds()
    {
        using var model = new VideoLISA<double>(Arch(), new DeterministicTextEncoder<double>());
        Assert.NotNull(model);
        Assert.True(model.SupportsTraining);
    }

    [Fact(Timeout = 120000)]
    public async Task VideoLISA_Predict_ReturnsOutput()
    {
        using var model = new VideoLISA<double>(Arch(), new DeterministicTextEncoder<double>());
        var output = model.Predict(Rand(1, 3, 32, 32));
        Assert.NotNull(output);
        Assert.True(output.Length > 0);
    }

    [Fact(Timeout = 120000)]
    public async Task VideoLISA_Dispose_DoesNotThrow()
    {
        var model = new VideoLISA<double>(Arch(), new DeterministicTextEncoder<double>());
        Assert.Null(Record.Exception(() => model.Dispose()));
    }

    #endregion

    #region OMGLLaVA

    [Fact(Timeout = 120000)]
    public async Task OMGLLaVA_Construction_Succeeds()
    {
        using var model = new OMGLLaVA<double>(Arch(), new DeterministicTextEncoder<double>());
        Assert.NotNull(model);
        Assert.True(model.SupportsTraining);
    }

    [Fact(Timeout = 120000)]
    public async Task OMGLLaVA_Predict_ReturnsOutput()
    {
        using var model = new OMGLLaVA<double>(Arch(), new DeterministicTextEncoder<double>());
        var output = model.Predict(Rand(1, 3, 32, 32));
        Assert.NotNull(output);
        Assert.True(output.Length > 0);
    }

    [Fact(Timeout = 120000)]
    public async Task OMGLLaVA_Dispose_DoesNotThrow()
    {
        var model = new OMGLLaVA<double>(Arch(), new DeterministicTextEncoder<double>());
        Assert.Null(Record.Exception(() => model.Dispose()));
    }

    #endregion

    #region PixelLM

    [Fact(Timeout = 120000)]
    public async Task PixelLM_Construction_Succeeds()
    {
        using var model = new PixelLM<double>(Arch(), new DeterministicTextEncoder<double>(), options: new PixelLMOptions { ClipImageSize = 28, ClipPatchSize = 7, ClipHidden = 32, ClipLayers = 11, ClipHeads = 4, ClipIntermediate = 64, LlmVocabSize = 300, LlmHidden = 32, LlmLayers = 2, LlmHeads = 4, LlmIntermediate = 64, LoraRank = 4, LoraAlpha = 8, LoraDropout = 0, PromptDimension = 32, MaskDecoderDepth = 1, MaskDecoderMlpDimension = 64, MaskDecoderHeads = 2 });
        Assert.NotNull(model);
        Assert.True(model.SupportsTraining);
    }

    [Fact(Timeout = 120000)]
    public async Task PixelLM_Predict_ReturnsOutput()
    {
        using var model = new PixelLM<double>(Arch(), new DeterministicTextEncoder<double>(), options: new PixelLMOptions { ClipImageSize = 28, ClipPatchSize = 7, ClipHidden = 32, ClipLayers = 11, ClipHeads = 4, ClipIntermediate = 64, LlmVocabSize = 300, LlmHidden = 32, LlmLayers = 2, LlmHeads = 4, LlmIntermediate = 64, LoraRank = 4, LoraAlpha = 8, LoraDropout = 0, PromptDimension = 32, MaskDecoderDepth = 1, MaskDecoderMlpDimension = 64, MaskDecoderHeads = 2 });
        var output = model.Predict(Rand(1, 3, 32, 32));
        Assert.NotNull(output);
        Assert.True(output.Length > 0);
    }

    [Fact(Timeout = 120000)]
    public async Task PixelLM_Dispose_DoesNotThrow()
    {
        var model = new PixelLM<double>(Arch(), new DeterministicTextEncoder<double>(), options: new PixelLMOptions { ClipImageSize = 28, ClipPatchSize = 7, ClipHidden = 32, ClipLayers = 11, ClipHeads = 4, ClipIntermediate = 64, LlmVocabSize = 300, LlmHidden = 32, LlmLayers = 2, LlmHeads = 4, LlmIntermediate = 64, LoraRank = 4, LoraAlpha = 8, LoraDropout = 0, PromptDimension = 32, MaskDecoderDepth = 1, MaskDecoderMlpDimension = 64, MaskDecoderHeads = 2 });
        Assert.Null(Record.Exception(() => model.Dispose()));
    }

    #endregion
}

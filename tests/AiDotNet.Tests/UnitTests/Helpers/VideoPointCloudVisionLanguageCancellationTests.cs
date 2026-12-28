using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.PointCloud.Models;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Video.Motion;
using AiDotNet.Video.Options;
using AiDotNet.VisionLanguage.Robotics;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Helpers;

/// <summary>
/// Verifies cooperative <see cref="BuildCancellation.ThrowIfRequested"/> checks in iterative loops
/// across Video, PointCloud, and VisionLanguage models.
/// </summary>
public class VideoPointCloudVisionLanguageCancellationTests
{
    [Fact]
    public void PointNet_ForwardWithMemory_ThrowsWhenPreCancelled()
    {
        var model = new PointNet<float>(new PointNetOptions
        {
            NumClasses = 4,
            InputFeatureDim = 3,
            UseInputTransform = false,
            UseFeatureTransform = false,
            InputMlpChannels = [8],
            FeatureMlpChannels = [8],
            ClassifierChannels = []
        });
        var cloud = new Tensor<float>([8, 3]);

        using var cts = new CancellationTokenSource();
        cts.Cancel();
        using var scope = BuildCancellation.Enter(cts.Token);

        Assert.Throws<OperationCanceledException>(() => model.ForwardWithMemory(cloud));
    }

    [Fact]
    public void DGCNN_ForwardWithMemory_ThrowsWhenPreCancelled()
    {
        var model = new DGCNN<float>(new DGCNNOptions
        {
            NumClasses = 4,
            InputFeatureDim = 3,
            KnnK = 3,
            EdgeConvChannels = [8, 8],
            ClassifierChannels = [],
            UseDropout = false
        });
        var cloud = new Tensor<float>([8, 3]);

        using var cts = new CancellationTokenSource();
        cts.Cancel();
        using var scope = BuildCancellation.Enter(cts.Token);

        Assert.Throws<OperationCanceledException>(() => model.ForwardWithMemory(cloud));
    }

    [Fact]
    public void GR00TFlowMatchingActionHead_Generate_ThrowsWhenPreCancelled()
    {
        int calls = 0;
        var head = new GR00TFlowMatchingActionHead<float>(
            (x, t, latent) =>
            {
                calls++;
                return new Tensor<float>(x._shape);
            },
            numIntegrationSteps: 16,
            seed: 42);
        var latent = new Tensor<float>([4]);

        using var cts = new CancellationTokenSource();
        cts.Cancel();
        using var scope = BuildCancellation.Enter(cts.Token);

        Assert.Throws<OperationCanceledException>(() => head.Generate(actionDimension: 4, system2Latent: latent));
        Assert.Equal(0, calls);
    }

    [Fact]
    public void GR00TFlowMatchingActionHead_Generate_StopsMidLoopWhenCancelled()
    {
        using var cts = new CancellationTokenSource();
        int calls = 0;
        var head = new GR00TFlowMatchingActionHead<float>(
            (x, t, latent) =>
            {
                calls++;
                if (calls == 2)
                {
                    cts.Cancel();
                }

                return new Tensor<float>(x._shape);
            },
            numIntegrationSteps: 20,
            seed: 42);
        var latent = new Tensor<float>([4]);

        using var scope = BuildCancellation.Enter(cts.Token);

        Assert.Throws<OperationCanceledException>(() => head.Generate(actionDimension: 4, system2Latent: latent));
        Assert.Equal(2, calls);
    }

    [Fact]
    public void RAFT_EstimateFlow_ThrowsWhenPreCancelled()
    {
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            inputHeight: 16,
            inputWidth: 16,
            inputDepth: 3,
            outputSize: 2);
        var model = new RAFT<float>(
            architecture,
            options: new RAFTOptions { NumFeatures = 16, NumIterations = 4 });
        var frame0 = new Tensor<float>([1, 3, 16, 16]);
        var frame1 = new Tensor<float>([1, 3, 16, 16]);

        using var cts = new CancellationTokenSource();
        cts.Cancel();
        using var scope = BuildCancellation.Enter(cts.Token);

        Assert.Throws<OperationCanceledException>(() => model.EstimateFlow(frame0, frame1));
    }
}

using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.SelfSupervisedLearning.Losses;
using AiDotNet.Validation;

namespace AiDotNet.SelfSupervisedLearning;

/// <summary>
/// MoCo v2 (Chen et al. 2020): <see cref="MoCo{T}"/> with a projector of two layers, blurred views, a cosine schedule and a higher
/// temperature.
/// </summary>
/// <typeparam name="T">The numeric type used for computations (typically float or double).</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Prefer it to the first version for convolutional networks.</para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Embedding)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Improved Baselines with Momentum Contrastive Learning", "https://arxiv.org/abs/2003.04297", Year = 2020, Authors = "Xinlei Chen, Haoqi Fan, Ross Girshick, Kaiming He")]
public class MoCoV2<T> : MoCo<T>
{
    /// <summary>Creates MoCo v2 with its published projector.</summary>
    /// <param name="encoder">The network that learns; its output is <c>[samples, width]</c>.</param>
    /// <param name="encoderOutputDimension">The width of the encoder's output.</param>
    /// <param name="config">The settings, or null for the published ones.</param>
    public MoCoV2(INeuralNetwork<T> encoder, int encoderOutputDimension, SelfSupervisedLearningConfig<T>? config = null)
        : base(encoder, Head(encoderOutputDimension, config, config?.MoCo?.UseMLPProjector ?? true), config)
    {
    }

    /// <summary>Creates MoCo v2 with a projector of your own.</summary>
    /// <param name="encoder">The network that learns.</param>
    /// <param name="projector">The projector.</param>
    /// <param name="config">The settings, or null for the published ones.</param>
    public MoCoV2(INeuralNetwork<T> encoder, IProjectorHead<T> projector, SelfSupervisedLearningConfig<T>? config = null)
        : base(encoder, projector, config)
    {
    }

    /// <inheritdoc />
    public override string Name => "MoCo v2";

    /// <inheritdoc />
    protected override double DefaultTemperature => 0.2;

    /// <inheritdoc />
    protected override ViewAugmentation FirstView => SelfSupervisedLearningAugmentationPolicies<T>.MoCoV2;

    /// <inheritdoc />
    protected override SelfSupervisedLearningRecipe Recipe
    {
        get
        {
            var recipe = base.Recipe;
            recipe.CosineDecay = true;
            return recipe;
        }
    }
}

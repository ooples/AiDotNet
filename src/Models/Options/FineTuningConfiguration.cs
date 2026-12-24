using AiDotNet.Interfaces;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration for fine-tuning during model building.
/// </summary>
/// <remarks>
/// <para>
/// This configuration controls whether fine-tuning is enabled and which method/implementation is used.
/// When enabled and no custom implementation is provided, the method that
/// <see cref="FineTuningOptions{T}.MethodType"/> names is used with the configured options.
/// </para>
/// <para><b>For Beginners:</b> This is the fine-tuning "on/off switch" and settings bundle.
/// You can leave it alone to skip fine-tuning, or configure it to apply preference learning,
/// RLHF, or other alignment techniques after initial training.</para>
/// </remarks>
/// <typeparam name="T">The numeric data type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type for the model.</typeparam>
/// <typeparam name="TOutput">The output data type for the model.</typeparam>
public class FineTuningConfiguration<T, TInput, TOutput>
{
    /// <summary>
    /// Gets or sets whether fine-tuning is enabled.
    /// </summary>
    /// <remarks>
    /// When false, fine-tuning is skipped during model building.
    /// </remarks>
    public bool Enabled { get; set; } = false;

    /// <summary>
    /// Gets or sets the fine-tuning options.
    /// </summary>
    public FineTuningOptions<T> Options { get; set; } = new();

    /// <summary>
    /// Gets or sets an optional custom fine-tuning implementation.
    /// </summary>
    /// <remarks>
    /// When provided, this implementation is used instead of the default.
    /// </remarks>
    public IFineTuning<T, TInput, TOutput>? Implementation { get; set; }

    /// <summary>
    /// Gets or sets the training data for fine-tuning.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This data is used during the fine-tuning phase in BuildAsync.
    /// Different fine-tuning methods require different data:
    /// </para>
    /// <list type="bullet">
    /// <item><term>SFT</term><description>Requires Inputs and Outputs</description></item>
    /// <item><term>DPO/SimPO</term><description>Requires Inputs, ChosenOutputs, RejectedOutputs</description></item>
    /// <item><term>RLHF/GRPO</term><description>Requires Inputs and RewardFunction</description></item>
    /// </list>
    /// </remarks>
    public FineTuningData<T, TInput, TOutput>? TrainingData { get; set; }

    /// <summary>
    /// Gets or sets the function that scores an answer, for methods that learn from rewards.
    /// </summary>
    /// <remarks>
    /// RLHF and GRPO need it, because the model writes the answers during training. RSO uses it to choose among its own answers. It
    /// takes a question and an answer; the higher the result, the better the answer. It is not saved with the model;
    /// <c>AiModelResult.TrainingNotices</c> says that one was used.
    /// </remarks>
    public Func<TInput, TOutput, double>? RewardFunction { get; set; }

    /// <summary>
    /// Checks that the chosen method has what it needs. <c>BuildAsync</c> calls this before any training starts.
    /// </summary>
    /// <exception cref="InvalidOperationException">RLHF, PPO or GRPO is chosen and <see cref="RewardFunction"/> is missing.</exception>
    public void Validate()
    {
        if (Enabled && Implementation is null && RewardFunction is null
            && Options.MethodType is (FineTuningMethodType.RLHF or FineTuningMethodType.PPO or FineTuningMethodType.GRPO))
        {
            throw new InvalidOperationException($"{Options.MethodType} scores answers that the model writes during training, so it needs "
                + "FineTuningConfiguration.RewardFunction.");
        }
    }
}

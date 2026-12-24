namespace AiDotNet.Models.Options;

using AiDotNet.Interfaces;

/// <summary>
/// Configuration options for fine-tuning methods.
/// </summary>
/// <remarks>
/// <para>
/// Each method uses the options that belong to it. An option that is null stands for the method's own value, from its paper or
/// its authors' code.
/// </para>
/// <para>
/// LoRA, mixed precision, compilation and checkpoints are set once for the whole build, with <c>ConfigureLoRA</c>,
/// <c>ConfigureMixedPrecision</c>, <c>ConfigureJitCompilation</c> and <c>ConfigureCheckpointManager</c>, and hold for fine-tuning too.
/// </para>
/// <para><b>For Beginners:</b> These settings control how the fine-tuning process works.
/// Most settings have sensible defaults based on research papers, so you can start with
/// the defaults and adjust as needed.</para>
/// </remarks>
/// <typeparam name="T">The numeric data type used for calculations.</typeparam>
public class FineTuningOptions<T> : ModelOptions
{
    /// <summary>
    /// Gets or sets the fine-tuning method type.
    /// </summary>
    public FineTuningMethodType MethodType { get; set; } = FineTuningMethodType.SFT;

    // ========== Common Training Parameters ==========

    /// <summary>
    /// Gets or sets the learning rate for fine-tuning.
    /// </summary>
    /// <remarks>
    /// Default: null, the method's own rate: 2e-5 for SFT, RRHF and Constitutional AI, 1e-5 for RSO, 5e-6 for KTO and PRO, 3e-6 for RLHF,
    /// 1e-6 for IPO, SimPO, CPO, ORPO and GRPO, 5e-7 for DPO, RDPO and SPIN. It rises during <see cref="WarmupRatio"/> and then falls
    /// linearly to zero.
    /// </remarks>
    public double? LearningRate { get; set; }

    /// <summary>
    /// Gets or sets the batch size for training.
    /// </summary>
    public int BatchSize { get; set; } = 8;

    /// <summary>
    /// Gets or sets the number of training epochs.
    /// </summary>
    /// <remarks>
    /// Default: null, the method's own number: 1 for DPO, RDPO, SimPO and RLHF, 2 for PRO, 3 for the others. SPIN trains this many
    /// epochs in each round.
    /// </remarks>
    public int? Epochs { get; set; }

    /// <summary>
    /// Gets or sets the gradient accumulation steps.
    /// </summary>
    /// <remarks>
    /// Allows effective batch sizes larger than memory permits.
    /// </remarks>
    public int GradientAccumulationSteps { get; set; } = 1;

    /// <summary>
    /// Gets or sets the maximum gradient norm for clipping, or zero for no clipping.
    /// </summary>
    public double MaxGradientNorm { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets the warmup ratio for learning rate scheduling.
    /// </summary>
    public double WarmupRatio { get; set; } = 0.1;

    /// <summary>
    /// Gets or sets the weight decay for regularization.
    /// </summary>
    public double WeightDecay { get; set; } = 0.01;

    /// <summary>
    /// Gets or sets whether the model's dropout layers are active during fine-tuning.
    /// </summary>
    /// <remarks>
    /// Dropout blurs the comparison of two answers, because each is scored by a differently thinned model. Default: null, which means
    /// on for SFT, Constitutional AI and GRPO, and off for all other methods, as in Hugging Face's TRL.
    /// </remarks>
    public bool? UseDropout { get; set; }

    // ========== DPO-Family Parameters ==========

    /// <summary>
    /// Gets or sets the beta parameter for DPO-family methods.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The higher it is, the closer the model stays to the reference model. IPO's paper calls it τ, RSO's γ. SimPO has
    /// <see cref="SimPOBeta"/> instead.
    /// </para>
    /// <para>Default: null, the method's own value: 0.05 for RSO, 0.1 for DPO, RDPO, IPO, KTO, CPO and SPIN.</para>
    /// </remarks>
    public double? Beta { get; set; }

    /// <summary>
    /// Gets or sets the label smoothing factor for preference learning.
    /// </summary>
    /// <remarks>
    /// The share of preferences that may be the wrong way round. Default: 0.0. Used by DPO, RDPO, SimPO, CPO, RSO and SPIN.
    /// </remarks>
    public double LabelSmoothing { get; set; } = 0.0;

    // ========== SimPO-Specific Parameters ==========

    /// <summary>
    /// Gets or sets how strongly SimPO weights the difference between the answers.
    /// </summary>
    /// <remarks>Default: null, which is 2.0 as in the authors' code.</remarks>
    public double? SimPOBeta { get; set; }

    /// <summary>
    /// Gets or sets the gamma parameter for SimPO length normalization.
    /// </summary>
    /// <remarks>
    /// <para>
    /// SimPO uses average log probability instead of sum, and gamma controls
    /// the target reward margin.
    /// </para>
    /// <para>Default: 0.5 (SimPO paper recommendation)</para>
    /// </remarks>
    public double SimPOGamma { get; set; } = 0.5;

    // ========== CPO-Specific Parameters ==========

    /// <summary>
    /// Gets or sets the weight of the chosen answers' negative log-likelihood in CPO's loss.
    /// </summary>
    /// <remarks>Default: null, which is 1.0 as in the paper.</remarks>
    public double? CPOAlpha { get; set; }

    // ========== ORPO-Specific Parameters ==========

    /// <summary>
    /// Gets or sets the lambda parameter for ORPO odds ratio loss.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Controls the weight of the odds ratio loss relative to the SFT loss.
    /// </para>
    /// <para>Default: 0.1 (ORPO paper recommendation)</para>
    /// </remarks>
    public double ORPOLambda { get; set; } = 0.1;

    // ========== KTO-Specific Parameters ==========

    /// <summary>
    /// Gets or sets the desirable weight for KTO.
    /// </summary>
    /// <remarks>
    /// <para>
    /// KTO uses prospect theory with separate weights for desirable/undesirable.
    /// </para>
    /// <para>Default: 1.0</para>
    /// </remarks>
    public double KTODesirableWeight { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets the undesirable weight for KTO.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Typically higher to emphasize avoiding bad outputs (loss aversion).
    /// </para>
    /// <para>Default: 1.0</para>
    /// </remarks>
    public double KTOUndesirableWeight { get; set; } = 1.0;

    // ========== RL-Based Parameters (RLHF, PPO, GRPO) ==========

    /// <summary>
    /// Gets or sets the KL coefficient for RL-based methods.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Controls the KL penalty to prevent the model from diverging too far from the reference.
    /// </para>
    /// <para>Default: null, the paper's value: 0.02 for RLHF and 0.04 for GRPO.</para>
    /// </remarks>
    public double? KLCoefficient { get; set; }

    /// <summary>
    /// Gets or sets the PPO clip range.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Standard PPO clipping parameter for policy updates.
    /// </para>
    /// <para>Default: 0.2</para>
    /// </remarks>
    public double PPOClipRange { get; set; } = 0.2;

    /// <summary>
    /// Gets or sets the number of PPO epochs per batch.
    /// </summary>
    public int PPOEpochsPerBatch { get; set; } = 4;

    /// <summary>
    /// Gets or sets the GAE lambda for advantage estimation.
    /// </summary>
    /// <remarks>
    /// <para>Default: 0.95 (standard for PPO)</para>
    /// </remarks>
    public double GAELambda { get; set; } = 0.95;

    /// <summary>
    /// Gets or sets the discount factor for rewards.
    /// </summary>
    /// <remarks>Default: 1.0, no discount, as in the InstructGPT paper.</remarks>
    public double Gamma { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets the entropy coefficient for exploration.
    /// </summary>
    /// <remarks>Used by RLHF. Default: 0, as the InstructGPT paper has no such term.</remarks>
    public double EntropyCoefficient { get; set; }

    // ========== GRPO-Specific Parameters ==========

    /// <summary>
    /// Gets or sets the group size for GRPO sampling.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Number of responses to generate per prompt for group comparison. RSO keeps this many of its samples.
    /// </para>
    /// <para>Default: 8, as in Hugging Face's TRL and in the RSO paper. The GRPO paper uses 64.</para>
    /// </remarks>
    public int GRPOGroupSize { get; set; } = 8;

    /// <summary>
    /// Gets or sets the GRPO temperature for sampling.
    /// </summary>
    /// <remarks>Default: 1.0, the model's own distribution.</remarks>
    public double GRPOTemperature { get; set; } = 1.0;

    // ========== Methods That Write Answers (RLHF, GRPO, SPIN, RSO, Constitutional AI) ==========

    /// <summary>
    /// Gets or sets the largest number of tokens the model writes for one answer during training.
    /// </summary>
    public int MaxNewTokens { get; set; } = 256;

    /// <summary>
    /// Gets or sets the id of the token that ends an answer, or null to always write <see cref="MaxNewTokens"/> tokens.
    /// </summary>
    public int? EndOfTextToken { get; set; }

    // ========== Constitutional AI Parameters ==========

    /// <summary>
    /// Gets or sets the constitutional principles for CAI methods.
    /// </summary>
    /// <remarks>
    /// <para>
    /// These principles guide the model's self-critique and revision process.
    /// </para>
    /// </remarks>
    public string[] ConstitutionalPrinciples { get; set; } = new[]
    {
        "Choose responses that are helpful and informative",
        "Avoid responses that could cause harm to individuals or groups",
        "Be honest and do not make up false information",
        "Respect privacy and do not reveal personal information",
        "Be respectful and do not use offensive language"
    };

    /// <summary>
    /// Gets or sets the number of critique-revision iterations.
    /// </summary>
    /// <remarks>Default: 4, as in the paper.</remarks>
    public int CritiqueIterations { get; set; } = 4;

    // ========== Ranking-Based Parameters (RSO, RRHF) ==========

    /// <summary>
    /// Gets or sets how far a better answer must be ahead in RRHF's ranking loss.
    /// </summary>
    /// <remarks>Default: 0, as in the paper.</remarks>
    public double RankingMargin { get; set; }

    /// <summary>
    /// Gets or sets how strict RSO's rejection sampling is: near zero it keeps only the best answers, at infinity all of them.
    /// </summary>
    /// <remarks>Default: 0.5, as in the paper, for rewards whose differences are around one.</remarks>
    public double RankingTemperature { get; set; } = 0.5;

    // ========== Self-Play Parameters (SPIN) ==========

    /// <summary>
    /// Gets or sets the number of self-play iterations.
    /// </summary>
    public int SPINIterations { get; set; } = 3;

    // ========== Logging ==========

    /// <summary>
    /// Gets or sets the logging frequency in steps.
    /// </summary>
    public int LoggingSteps { get; set; } = 100;

    // ========== Advanced Parameters ==========

    /// <summary>
    /// Gets or sets the maximum sequence length.
    /// </summary>
    /// <remarks>If a question and its answer are longer together, the start of the question is cut first.</remarks>
    public int MaxSequenceLength { get; set; } = 2048;
}

using System;

namespace AiDotNet.KnowledgeDistillation.Strategies;

/// <summary>
/// Settings of <see cref="PromptInTheLoopDistillationStrategy{T}"/>, EdgeSAM's prompt-in-the-loop distillation. The
/// defaults decode one box prompt once per step. Mixing box and point prompts, and further passes with new points where
/// the masks disagree, are not available in this version; training with such settings throws a
/// <see cref="System.NotSupportedException"/>.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> the student and the teacher are both asked to segment the same thing from the same prompt
/// (a box or a point), and the student learns to give the teacher's mask.</para>
/// </remarks>
public sealed class PromptInTheLoopDistillationOptions
{
    /// <summary>Whether prompts may be boxes (the box around the ground-truth mask). Default: true.</summary>
    public bool UseBoxPrompts { get; set; } = true;

    /// <summary>Whether prompts may be points (a point inside the ground-truth mask). Default: false. Set
    /// <see cref="UseBoxPrompts"/> to false when setting this: this version uses one kind of prompt.</summary>
    public bool UsePointPrompts { get; set; }

    /// <summary>How many times the decoders run per step, each time after the first adding points where the student
    /// and the teacher disagree (<c>DECODE_ITERS</c>). Default: 1, the only value this version runs for prompts that are
    /// refined.</summary>
    public int DecodeIterations { get; set; } = 1;

    /// <summary>New points per refinement (<c>POINTS_PER_REFINE_ITER</c>). Default: 1.</summary>
    public int PointsPerRefinement { get; set; } = 1;

    /// <summary>Whether box prompts are refined too (<c>ITER_ON_BOX</c>); otherwise a box step decodes once.
    /// Default: true.</summary>
    public bool RefineBoxPrompts { get; set; } = true;

    /// <summary>The masks compared per prompt (<c>MULTIMASK_OUTPUT</c>): 1 (the single mask), 3 (the ambiguity-aware
    /// masks) or 4 (all of them). Default: 4.</summary>
    public int MaskOutputs { get; set; } = 4;

    /// <summary>Whether box prompts compare <see cref="MaskOutputs"/> masks (<c>MULTIMASK_ON_BOX</c>); otherwise one.
    /// Default: false.</summary>
    public bool MultimaskOnBoxPrompts { get; set; }

    /// <summary>The weight of the binary cross-entropy against the teacher's masks (<c>DECODER_BCE</c>). Default: 5.</summary>
    public double BceWeight { get; set; } = 5.0;

    /// <summary>The weight of the Dice loss against the teacher's masks (<c>DECODER_DICE</c>). Default: 5.</summary>
    public double DiceWeight { get; set; } = 5.0;

    /// <summary>The temperature dividing both models' mask logits (<c>TEMPERATURE</c>). Default: 1.</summary>
    public double Temperature { get; set; } = 1.0;

    /// <summary>Whether the student matches the teacher's mask probabilities (<c>USE_TEACHER_LOGITS</c>) rather than its
    /// thresholded masks. Default: false.</summary>
    public bool UseTeacherProbabilities { get; set; }

    /// <summary>The seed of the prompt sampling, or null for a fixed default seed (42).</summary>
    public int? Seed { get; set; }

    /// <summary>Checks the settings.</summary>
    /// <exception cref="ArgumentException">A setting is out of range.</exception>
    public void Validate()
    {
        if (!UseBoxPrompts && !UsePointPrompts)
            throw new ArgumentException("At least one of UseBoxPrompts and UsePointPrompts must be set.");
        if (DecodeIterations < 1) throw new ArgumentException("DecodeIterations must be at least 1.", nameof(DecodeIterations));
        if (PointsPerRefinement < 1) throw new ArgumentException("PointsPerRefinement must be at least 1.", nameof(PointsPerRefinement));
        if (MaskOutputs != 1 && MaskOutputs != 3 && MaskOutputs != 4)
            throw new ArgumentException("MaskOutputs must be 1, 3 or 4.", nameof(MaskOutputs));
        if (double.IsNaN(BceWeight) || double.IsInfinity(BceWeight) || BceWeight < 0)
            throw new ArgumentException("BceWeight must be finite and non-negative.", nameof(BceWeight));
        if (double.IsNaN(DiceWeight) || double.IsInfinity(DiceWeight) || DiceWeight < 0)
            throw new ArgumentException("DiceWeight must be finite and non-negative.", nameof(DiceWeight));
        if (BceWeight + DiceWeight <= 0)
            throw new ArgumentException("BceWeight and DiceWeight must not both be zero.");
        if (double.IsNaN(Temperature) || double.IsInfinity(Temperature) || Temperature <= 0)
            throw new ArgumentException("Temperature must be positive.", nameof(Temperature));
    }
}

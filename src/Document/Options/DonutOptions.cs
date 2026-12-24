using AiDotNet.Attributes;

namespace AiDotNet.Document.Options;

/// <summary>
/// Options of <see cref="PixelToSequence.Donut{T}"/>. The defaults are the published base model and the authors' settings for
/// training it on a task.
/// </summary>
[PaperDefault(nameof(ImageHeight), 2560, Source = "Kim et al. 2022, Sec. 3.2: pages of 2560 x 1920 pixels")]
[PaperDefault(nameof(ImageWidth), 1920, Source = "Kim et al. 2022, Sec. 3.2: pages of 2560 x 1920 pixels")]
[PaperDefault(nameof(NumDecoderLayers), 4, Source = "Kim et al. 2022, Sec. 3.2: the first four layers of BART")]
[PaperDefault(nameof(MaxSequenceLength), 1536, Source = "Kim et al. 2022, Sec. 3.2: a maximum length of 1536 in the decoder")]
public class DonutOptions : DonutFamilyOptions
{
    /// <summary>Sets the published base model's sizes.</summary>
    public DonutOptions()
    {
        ImageHeight = 2560;
        ImageWidth = 1920;
        WindowSize = 10;
        NumDecoderLayers = 4;
        MaxSequenceLength = 1536;
        VocabSize = 57525;
        TieWordEmbeddings = true;
        LearningRate = 3e-5;
        MaxGradNorm = 1.0;
    }

    /// <summary>Steps over which the learning rate rises from 0 (default 300, the authors' setting for receipts).</summary>
    public int WarmupSteps { get; set; } = 300;

    /// <summary>Steps after which the learning rate has fallen back to 0 along a half cosine (default 3000, the authors' setting for
    /// receipts).</summary>
    public int TrainingSteps { get; set; } = 3000;

    /// <summary>How a question is put to the model, with <c>{0}</c> for the question (default: as the published document question
    /// answering checkpoint expects).</summary>
    public string QuestionPrompt { get; set; } = "<s_docvqa><s_question>{0}</s_question><s_answer>";

    /// <summary>The prompt that makes the model write all text of a page (default <c>&lt;s_synthdog&gt;</c>, the base model's
    /// training task).</summary>
    public string ReadingPrompt { get; set; } = "<s_synthdog>";

    /// <inheritdoc/>
    public override void Validate()
    {
        base.Validate();
        Require(TrainingSteps, nameof(TrainingSteps));
        RequireNonNegative(WarmupSteps, nameof(WarmupSteps));
        if (WarmupSteps > TrainingSteps)
            throw new ArgumentException($"WarmupSteps is {WarmupSteps}, more than the {TrainingSteps} TrainingSteps.", OptionsParameterName);
        if (QuestionPrompt is null || !QuestionPrompt.Contains("{0}"))
            throw new ArgumentException("QuestionPrompt needs a {0} where the question goes.", OptionsParameterName);
        if (string.IsNullOrWhiteSpace(ReadingPrompt)) throw new ArgumentException("ReadingPrompt is empty.", OptionsParameterName);
    }
}

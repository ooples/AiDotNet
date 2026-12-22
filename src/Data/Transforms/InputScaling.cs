using AiDotNet.Enums;
using AiDotNet.Models.Options;
using Newtonsoft.Json;

namespace AiDotNet.Data.Transforms;

internal enum InputScalingKind
{
    /// <summary>Pixels, divided by 255.</summary>
    Pixels = 1,

    /// <summary>Sound samples, divided by the largest value of each file's bit depth.</summary>
    AudioSamples = 2,
}

/// <summary>The fixed scaling a data loader built into its rows, as a result keeps it for new inputs.</summary>
internal sealed class InputScaling
{
    // Louder than any scaled sound, with the same room for overshoot as for pixels.
    private const double LoudestScaledSample = 2.0;

    [JsonProperty]
    public InputScalingKind Kind { get; private set; }

    /// <summary>Whether the rows were scaled, or trained on as they were stored.</summary>
    [JsonProperty]
    public bool Scaled { get; private set; }

    /// <summary>The first scaled column of the last axis.</summary>
    [JsonProperty]
    public int FirstColumn { get; private set; }

    /// <summary>How many columns of the last axis are scaled; 0 when everything is.</summary>
    [JsonProperty]
    public int Columns { get; private set; }

    [JsonProperty]
    public PixelValueLimits Limits { get; private set; } = new();

    public static InputScaling Pixels(bool scaled) => new() { Kind = InputScalingKind.Pixels, Scaled = scaled };

    public static InputScaling PixelColumns(bool scaled, int first, int count)
        => new() { Kind = InputScalingKind.Pixels, Scaled = scaled, FirstColumn = first, Columns = count };

    public static InputScaling Audio(bool scaled) => new() { Kind = InputScalingKind.AudioSamples, Scaled = scaled };

    public InputScaling With(PixelValueLimits limits)
        => new() { Kind = Kind, Scaled = Scaled, FirstColumn = FirstColumn, Columns = Columns, Limits = limits };

    /// <summary>Whether it can be repeated on new inputs.</summary>
    [JsonIgnore]
    public bool CanApply => Scaled && Kind == InputScalingKind.Pixels;

    /// <summary>What the model was trained on.</summary>
    [JsonIgnore]
    public string TrainedOn => (Kind, Scaled) switch
    {
        (InputScalingKind.Pixels, true) => $"{Subject} from 0 to 1 (divided by 255)",
        (InputScalingKind.Pixels, false) => $"{Subject} from 0 to 255",
        (_, true) => "sound samples from -1 to 1 (divided by the largest value of each file's bit depth)",
        _ => "sound samples as each file stores them",
    };

    private string Subject => Columns == 0 ? "pixel values" : "colours";

    /// <summary>Refuses a setting that asks for what cannot be done.</summary>
    public void Require(NewInputTransformation setting)
    {
        if (setting != NewInputTransformation.On || Kind != InputScalingKind.AudioSamples || !Scaled) return;
        throw new InvalidOperationException(
            "Sound samples cannot be scaled by the model: the divisor depends on the bit depth of the file they come from. " +
            "Scale new samples to -1..1 yourself.");
    }

    /// <summary>Scales an input when the setting asks for it. One decision for the whole input.</summary>
    /// <param name="notice">What the user should know about this input, or null.</param>
    public Tensor<T> Prepare<T>(Tensor<T> input, NewInputTransformation setting, out string? notice)
    {
        notice = null;
        if (setting == NewInputTransformation.Off || input.Length == 0) return input;
        int width = input.Shape[input.Shape.Length - 1];
        if (Columns > 0 && width < FirstColumn + Columns) return input;
        if (setting == NewInputTransformation.On) return CanApply ? Divide(input, width) : input;

        var (lowest, highest, finite) = Range(input, width);
        if (Kind == InputScalingKind.AudioSamples)
        {
            if (Scaled && (!finite || lowest < -LoudestScaledSample || highest > LoudestScaledSample))
            {
                notice = $"The model was trained on {TrainedOn}, and this input has {Found(lowest, highest, finite)}. " +
                    "It was not scaled: scale new samples to -1..1 first.";
            }

            return input;
        }

        if (!finite || lowest < Limits.MinimumValue || highest > Limits.PixelMaximum)
        {
            notice = $"The model was trained on {TrainedOn}, and this input has {Found(lowest, highest, finite)}, which " +
                "fits neither 0 to 1 nor 0 to 255. It was used as it is.";
            return input;
        }

        if (!Scaled)
        {
            // Whole numbers this small may be a dark image from 0 to 255.
            if (highest <= Limits.ScaledMaximum && !OnlyWholeNumbers(input, width))
            {
                notice = $"The model was trained on {TrainedOn}, and this input has {Found(lowest, highest, finite)}. " +
                    "It was used as it is: multiply it by 255 first if it is scaled to 0 to 1.";
            }

            return input;
        }

        if (highest > Limits.ScaledMaximum) return Divide(input, width);
        if (OnlyWholeNumbers(input, width))
        {
            notice = $"This input has only whole numbers up to {highest:G4}. It was taken as scaled to 0 to 1, but could also " +
                "be an almost black image from 0 to 255. Set TransformNewInputs of the result to On to divide by 255 " +
                "always, or to Off to never do it.";
        }

        return input;
    }

    private static string Found(double lowest, double highest, bool finite)
        => finite ? $"values from {lowest:G4} to {highest:G4}" : "values that are not finite";

    private bool IsScaledColumn(int index, int width)
    {
        if (Columns == 0) return true;
        int column = index % width;
        return column >= FirstColumn && column < FirstColumn + Columns;
    }

    private (double Lowest, double Highest, bool Finite) Range<T>(Tensor<T> input, int width)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var values = input.Contiguous().AsSpan();
        double lowest = double.PositiveInfinity, highest = double.NegativeInfinity;
        for (int i = 0; i < values.Length; i++)
        {
            if (!IsScaledColumn(i, width)) continue;
            double value = numOps.ToDouble(values[i]);
            if (double.IsNaN(value) || double.IsInfinity(value)) return (lowest, highest, false);
            if (value < lowest) lowest = value;
            if (value > highest) highest = value;
        }

        return (lowest, highest, true);
    }

    private bool OnlyWholeNumbers<T>(Tensor<T> input, int width)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var values = input.Contiguous().AsSpan();
        for (int i = 0; i < values.Length; i++)
        {
            if (!IsScaledColumn(i, width)) continue;
            double value = numOps.ToDouble(values[i]);
            if (value != Math.Floor(value)) return false;
        }

        return true;
    }

    // In double and rounded once, as the loaders do it, so an image gives the same values either way.
    private Tensor<T> Divide<T>(Tensor<T> input, int width)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var result = input.Contiguous().AsSpan().ToArray();
        for (int i = 0; i < result.Length; i++)
        {
            if (IsScaledColumn(i, width)) result[i] = numOps.FromDouble(numOps.ToDouble(result[i]) / 255.0);
        }

        return new Tensor<T>(result, input.Shape.ToArray());
    }
}

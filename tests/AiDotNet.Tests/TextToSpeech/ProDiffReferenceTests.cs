using AiDotNet.Enums;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech;
using AiDotNet.TextToSpeech.Classic;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech;

/// <summary>ProDiff's schedules, losses and sampling against the released code with the same weights, condition and noise
/// (<c>tools/reference-data/prodiff_reference.py</c>).</summary>
public class ProDiffReferenceTests
{
    private static readonly Lazy<JObject> Reference = new(() => JObject.Parse(File.ReadAllText(
        Path.Combine(AppContext.BaseDirectory, "TextToSpeech", "ReferenceData", "prodiff_reference.json"))));

    private static JToken Entry(string name) => PrivateState.NotNull(Reference.Value[name], name);

    private static double[] Numbers(JToken token) => token.ToObject<double[]>() ?? [];

    private static Tensor<double> Matrix(string name)
    {
        var rows = Entry(name).ToObject<double[][]>() ?? [];
        return new Tensor<double>(rows.SelectMany(r => r).ToArray(), [rows.Length, rows[0].Length]);
    }

    private static TorchTensorSource Weights(string name)
    {
        var state = Entry(name);
        return TorchTensorSource.From((string key) => state[key] is { } values ? Numbers(values) : null);
    }

    private static ProDiff<double> Create(ProDiffNoiseSchedule schedule = ProDiffNoiseSchedule.VpSde,
        ProDiffRecipe recipe = ProDiffRecipe.Released, double minBeta = 0.1, double maxBeta = 40.0,
        int teacherSteps = 4, double cosineOffset = 0.008, int studentSteps = 2) => new(
        new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 8, outputSize: 8) { RandomSeed = 11 },
        new ProDiffOptions
        {
            EncoderDim = 6, HiddenDim = 6, NumHeads = 2, NumEncoderLayers = 1, FftFilterSize = 8, PrenetLayers = 1, DropoutRate = 0,
            VariancePredictorFilterSize = 8, VariancePredictorDropout = 0, NumPitchBins = 8, NumEnergyBins = 8, DenoiserLayers = 2,
            DenoiserChannels = 8, MelChannels = 8, FftSize = 64, HopSize = 16, SampleRate = 8000, NoiseSchedule = schedule, Recipe = recipe,
            MinBeta = minBeta, MaxBeta = maxBeta, CosineScheduleOffset = cosineOffset,
            TeacherDiffusionSteps = teacherSteps, NumDiffusionSteps = studentSteps,
        });

    private static ProDiffDenoiser<double> Denoiser(ProDiff<double> model) => PrivateState.NotNull(model.Denoiser, "the denoiser");

    private static ProDiff<double> Teacher()
    {
        var model = Create();
        Denoiser(model).LoadTorchWeights(Weights("teacher_weights"));
        return model;
    }

    private static ProDiff<double> Student()
    {
        var model = Teacher();
        model.BeginDistillation();                       // freezes a copy of the teacher
        Denoiser(model).LoadTorchWeights(Weights("student_weights"));
        return model;
    }

    [Theory]
    [InlineData(ProDiffNoiseSchedule.VpSde, "vpsde")]
    [InlineData(ProDiffNoiseSchedule.Cosine, "cosine")]
    public void NoiseSchedule_IsTheReleasedOne(ProDiffNoiseSchedule schedule, string name)
    {
        var expected = Numbers(Entry(name));
        var actual = Create(schedule).CumulativeAlphas();
        Assert.Equal(expected.Length, actual.Length);
        for (int t = 0; t < expected.Length; t++) Assert.Equal(1.0, actual[t] / expected[t], 9);
    }

    [Fact]
    public void DegenerateNoisySteps_AreRejected()
    {
        foreach (double beta in new[] { 0.0, 10000.0 })
            Assert.Throws<ArgumentException>(() => Create(minBeta: beta, maxBeta: beta).CumulativeAlphas());
    }

    [Fact]
    public void PaperRecipe_StartsFromTheCleanSpectrogram()
    {
        var alphas = Create(ProDiffNoiseSchedule.Cosine, ProDiffRecipe.Paper).CumulativeAlphas();
        Assert.Equal(5, alphas.Length);
        Assert.Equal(1.0, alphas[0]);
        double F(double t) => Math.Pow(Math.Cos((t / 4 + 0.008) / 1.008 * Math.PI / 2), 2);
        Assert.Equal(F(2) / F(0), alphas[2], 12);
    }

    [Fact]
    public void TeacherLoss_AtEveryStep()
    {
        var model = Teacher();
        var expected = Numbers(Entry("teacher_losses"));
        for (int t = 0; t < expected.Length; t++)
            Assert.Equal(expected[t], model.DenoisingLoss(Matrix("condition"), Matrix("mel"), t, new StoredDraws())[0], 8);
    }

    [Fact]
    public void StudentLoss_AtBothSteps()
    {
        var model = Student();
        var expected = Numbers(Entry("student_losses"));
        for (int k = 0; k < expected.Length; k++)
            Assert.Equal(expected[k], model.DenoisingLoss(Matrix("condition"), Matrix("mel"), 2 * (k + 1), new StoredDraws())[0], 8);
    }

    [Theory]
    [InlineData(false, "teacher_sample")]
    [InlineData(true, "student_sample")]
    public void Sampling_GivesTheReleasedSpectrogram(bool distilled, string name)
    {
        var model = distilled ? Student() : Teacher();
        var expected = Matrix(name);
        var actual = model.Sample(Matrix("condition"), new StoredDraws());
        Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 8);
    }

    [Theory]
    [InlineData(ProDiffNoiseSchedule.VpSde, ProDiffNoiseSchedule.VpSde, ProDiffRecipe.Paper, 4, 0.1, 40.0, 0.008)]
    [InlineData(ProDiffNoiseSchedule.VpSde, ProDiffNoiseSchedule.Cosine, ProDiffRecipe.Released, 4, 0.1, 40.0, 0.008)]
    [InlineData(ProDiffNoiseSchedule.VpSde, ProDiffNoiseSchedule.VpSde, ProDiffRecipe.Released, 8, 0.1, 40.0, 0.008)]
    [InlineData(ProDiffNoiseSchedule.VpSde, ProDiffNoiseSchedule.VpSde, ProDiffRecipe.Released, 4, 0.2, 40.0, 0.008)]
    [InlineData(ProDiffNoiseSchedule.VpSde, ProDiffNoiseSchedule.VpSde, ProDiffRecipe.Released, 4, 0.1, 30.0, 0.008)]
    [InlineData(ProDiffNoiseSchedule.Cosine, ProDiffNoiseSchedule.Cosine, ProDiffRecipe.Released, 4, 0.1, 40.0, 0.015)]
    public void Distillation_RejectsIncompatibleTeachersBeforeCopyingWeights(ProDiffNoiseSchedule schedule,
        ProDiffNoiseSchedule teacherSchedule, ProDiffRecipe teacherRecipe, int steps, double min, double max, double offset)
    {
        using var model = Create(schedule);
        using var teacher = Create(teacherSchedule, teacherRecipe, min, max, steps, offset);
        Denoiser(teacher).LoadTorchWeights(Weights("teacher_weights"));
        var before = model.GetParameters().ToArray();
        var error = Assert.Throws<ArgumentException>(() => model.BeginDistillation(teacher));
        Assert.Equal("teacher", error.ParamName);
        Assert.Equal(ProDiffTrainingPhase.Teacher, model.CurrentPhase);
        Assert.Equal(before, model.GetParameters().ToArray());
    }

    [Fact]
    public void Distillation_AllowsDifferentStudentStepCountsAndUnusedScheduleSettings()
    {
        using var model = Create(studentSteps: 1);
        using var teacher = Create(cosineOffset: 0.1);
        model.BeginDistillation(teacher);
        Assert.Equal(ProDiffTrainingPhase.Distillation, model.CurrentPhase);
    }

    [Fact]
    public void ReleasedDistillation_LeavesTheEncoderAndAdaptorAsTheTeacherTrainedThem()
    {
        var model = Create();
        var sample = new TtsTrainingSample<double>
        {
            Tokens = new Tensor<double>([1.0, 2, 3], [3]), Mel = Matrix("mel"), Durations = [2, 3, 2],
            Pitch = new Tensor<double>([150.0, 160, 170, 165, 155, 150, 145], [7]), Energy = new Tensor<double>([1.0, 1.2, 1.1, 0.9, 1, 1.3, 1.1], [7]),
        };
        model.Train(sample);
        model.BeginDistillation();
        double[] Fixed() => model.Layers.SelectMany(layer => layer.GetParameters().ToArray()).ToArray();
        double[] Trained() => Denoiser(model).Layers.SelectMany(layer => layer.GetParameters().ToArray()).ToArray();
        double[] before = Fixed(), denoiser = Trained();

        model.Train(sample);

        Assert.Equal(before, Fixed());
        Assert.NotEqual(denoiser, Trained());
    }

    /// <summary>The fixture's uniform numbers, in order.</summary>
    private sealed class StoredDraws : Random
    {
        private readonly double[] _values = Numbers(Entry("uniforms"));
        private int _next;

        public override double NextDouble() => _values[_next++];
    }
}
